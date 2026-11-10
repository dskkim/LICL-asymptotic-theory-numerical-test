"""Bounded-memory, fixed offline contexts with deterministic chunk seeds.
Identical dataset for all arms; calibration is shared across n/datasets per pool.
"""
import hashlib
import numpy as np
from .data import sample_contexts

def parts(n,ell,d,sigma,seed,pool,chunk=16):
    seeds=np.random.SeedSequence(seed).spawn((n+chunk-1)//chunk)
    for j,start in enumerate(range(0,n,chunk)):
        yield start,sample_contexts(n=min(chunk,n-start),ell=ell,d=d,sigma=sigma,
            seed=int(seeds[j].generate_state(1)[0]),pool=pool,
            distribution='icl' if pool is None else 'train')

def reduced_features(tokens,d):
    x=tokens[:,:-1,:d];y=tokens[:,:-1,d];ell=x.shape[1]
    a=d*np.einsum('nld,nl->nd',x,y,dtype=np.float64)/ell
    S=np.einsum('nl,nl->n',y,y,dtype=np.float64)/ell
    v=np.column_stack((a,S))
    return (tokens[:,-1,:d,None]*v[:,None,:]).reshape(len(tokens),-1)

def training_data(n,ell,d,sigma,seed,pool):
    tokens=np.empty((n,ell+1,d+1),dtype=np.float32);targets=np.empty(n,dtype=np.float32)
    H=np.empty((n,d*(d+1)),dtype=np.float64);digest=hashlib.sha256()
    for start,c in parts(n,ell,d,sigma,seed,pool):
        end=start+len(c.targets);tokens[start:end]=c.tokens;targets[start:end]=c.targets
        H[start:end]=reduced_features(c.tokens,d)
        digest.update(memoryview(c.tokens).cast('B'));digest.update(memoryview(c.targets).cast('B'))
    return tokens,targets,H,digest.hexdigest()

def calibration(n,ell,d,sigma,seed,pool,predict=None):
    ys=[];hs=[];preds=[];digest=hashlib.sha256()
    for _,c in parts(n,ell,d,sigma,seed,pool):
        ys.append(c.targets);hs.append(reduced_features(c.tokens,d))
        digest.update(memoryview(c.tokens).cast('B'));digest.update(memoryview(c.targets).cast('B'))
        if predict is not None:preds.append(np.asarray(predict(c.tokens)))
    return np.concatenate(ys),np.concatenate(hs),None if predict is None else np.concatenate(preds),digest.hexdigest()