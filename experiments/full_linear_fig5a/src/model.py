"""Exact last-query adapter of Lu Fig.5A, preserving affine Q/K/V and readout.
Original Apache/MIT notices are retained in ../vendor. No effective-P training.
"""
import sys
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor'))
from transformerold import TransformerConfig

def original(d):
    return TransformerConfig(pos_emb=False,n_hidden=d,n_layers=1,n_mlp_layers=0,pure_linear_self_att=True).to_model()

def compress(tokens):
    # Actual generated tokens; no asymptotic statistic approximation.
    z=np.concatenate([tokens.astype(np.float64),np.ones((*tokens.shape[:-1],1))],axis=-1)
    return (z.transpose(0,2,1)@z/z.shape[1]).astype(np.float32),z[:,-1].astype(np.float32)

def predict(p,G,q,length):
    a=p['LinearSelfAttentionBlock_0']
    def affine(name):return jnp.concatenate([a[name]['kernel'],a[name]['bias'][None]],axis=0)
    Q,K,V=[affine(n) for n in ['query','key','value']]
    h=jnp.einsum('bi,ij->bj',q,Q)
    kv=jnp.einsum('ih,bij,jk->bhk',K,G,V)
    out=jnp.einsum('bh,bhk->bk',h,kv)*(length/jnp.sqrt(Q.shape[1]))
    return (out@p['Dense_0']['kernel']+p['Dense_0']['bias']).ravel()

def squared_norm(p):return sum(jnp.sum(x*x) for x in jax.tree_util.tree_leaves(p))
def objective(p,G,q,y,length,lam=0.):
    return jnp.mean((predict(p,G,q,length)-y)**2)+lam/2*squared_norm(p)

def decomposition(pred,target):
    f=np.asarray(pred,dtype=np.float64);y=np.asarray(target,dtype=np.float64)
    if f.ndim!=2 or f.shape[1]!=len(y) or len(f)<2:raise ValueError('Need R>=2 common-context predictions')
    e0=np.mean((f.mean(0)-y)**2);e1=np.mean((f-f.mean(0))**2);eq=np.mean((f-y)**2)
    np.testing.assert_allclose(eq,e0+e1,rtol=1e-12,atol=1e-12)
    R=len(f)
    return dict(EQ=float(eq),E0=float(e0),E1=float(e1),E1_unbiased=float(e1*R/(R-1)),E0_corrected=float(e0-e1/(R-1)),R=R)

def pooled_decomposition(pred,targets):
    # Never merge pool and dataset axes. Shape B,R,M and B,M.
    per=[decomposition(f,y) for f,y in zip(pred,targets)]
    return per,{k:float(np.mean([v[k] for v in per])) for k in ['EQ','E0','E1']}
