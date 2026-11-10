"""Same parameters/residual/LayerNorm as softmax; replace attention weights only.
G = mean([token,1] outer [token,1]), including masked query.
scale=N is literal softmax removal; scale=1 additionally divides scores by N.
"""
import jax
import jax.numpy as jnp
from flax import linen as nn

def apply(params,G,query,scale):
    emb=params['Dense_0'];E=jnp.concatenate((emb['kernel'],emb['bias'][None,:]),axis=0)
    h=query@E
    block=params['TransformerBlock_0'];att=block['SingleHeadSelfAttention_0']
    q=h@att['query']['kernel']
    # Algebraic reassociation q K^T (sum h h^T) V, not a kernel approximation.
    M=jnp.einsum('ai,nab,bj->nij',E,G,E)
    a=jnp.einsum('ni,nij->nj',q@att['key']['kernel'].T,M)@att['value']['kernel']
    x=h+scale*a/jnp.sqrt(h.shape[-1])
    pre=nn.LayerNorm().apply({'params':block['LayerNorm_0']},x)
    x=nn.LayerNorm().apply({'params':block['LayerNorm_1']},x+pre)
    out=params['Dense_1'];return (x@out['kernel']+out['bias'])[:,0]

def direct(params,tokens,normalize):
    emb=params['Dense_0'];h=tokens@emb['kernel']+emb['bias']
    block=params['TransformerBlock_0'];att=block['SingleHeadSelfAttention_0']
    q=h[:,-1:,:]@att['query']['kernel'];k=h@att['key']['kernel'];v=h@att['value']['kernel']
    scores=jnp.einsum('nqd,nkd->nqk',q,k)/jnp.sqrt(q.shape[-1])
    if normalize:scores=scores/tokens.shape[1]
    x=scores@v+h[:,-1:,:]
    pre=nn.LayerNorm().apply({'params':block['LayerNorm_0']},x)
    x=nn.LayerNorm().apply({'params':block['LayerNorm_1']},x+pre)
    out=params['Dense_1'];return (x@out['kernel']+out['bias'])[:,0,0]

def norm2(params):return sum(jnp.sum(x*x) for x in jax.tree_util.tree_leaves(params))
def objective(params,G,q,y,lam,scale):
    return jnp.mean((apply(params,G,q,scale)-y)**2)+.5*lam*norm2(params)