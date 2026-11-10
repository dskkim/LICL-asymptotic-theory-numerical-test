"""Exact final-token computation for upstream Fig.5B only (one block, no MLP/position).
Preserves parameters, query self-attention, both residuals and LayerNorms.
Does not initialize parameters; use the original model for initialization.
"""
import jax
import jax.numpy as jnp
from flax import linen as nn

def apply(params, tokens):
    emb=params["Dense_0"]
    h=tokens @ emb["kernel"] + emb["bias"]
    block=params["TransformerBlock_0"]
    att=block["SingleHeadSelfAttention_0"]
    q=h[:,-1:,:] @ att["query"]["kernel"]
    k=h @ att["key"]["kernel"]
    v=h @ att["value"]["kernel"]
    scores=jnp.einsum("...qd,...kd->...qk",q,k)/jnp.sqrt(q.shape[-1])
    x=jax.nn.softmax(scores,axis=-1) @ v + h[:,-1:,:]
    pre=nn.LayerNorm().apply({"params":block["LayerNorm_0"]},x)
    x=nn.LayerNorm().apply({"params":block["LayerNorm_1"]},x+pre)
    out=params["Dense_1"]
    return (x @ out["kernel"] + out["bias"])[:,0,0]
