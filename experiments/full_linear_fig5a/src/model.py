"""Exact last-query adapter of Lu Fig.5A, preserving affine Q/K/V and readout.
Original Apache/MIT notices are retained in ../vendor. No effective-P training.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"src"))
import numpy as np
import jax
import jax.numpy as jnp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor'))
from transformerold import TransformerConfig

def original(d):
    return TransformerConfig(pos_emb=False,n_hidden=d,n_layers=1,n_mlp_layers=0,pure_linear_self_att=True).to_model()

from licl.training.data.compression import compress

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

from licl.analysis.evaluation.ensemble import decomposition

from licl.analysis.evaluation.ensemble import pooled_decomposition
