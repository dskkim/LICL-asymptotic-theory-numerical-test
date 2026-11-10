"""Batched AdamW on the same reduced-linear parameters, explicit minibatches."""
import jax
import jax.numpy as jnp
import optax

def initialize(width, count):
    p=jnp.zeros((count,width),dtype=jnp.float64)
    state=jax.vmap(optax.adamw(1.).init)(p)
    return p,state

@jax.jit
def train_chunk(p,state,H,y,indices,lrs,decays):
    def update_one(p,s,g,lr,wd):
        tx=optax.adamw(lr,b1=.9,b2=.999,eps=1e-8,eps_root=0.,weight_decay=wd)
        upd,s=tx.update(g,s,p)
        return optax.apply_updates(p,upd),s
    def step(carry,ids):
        p,s=carry;x=H[ids];target=y[ids]
        residual=p@x.T-target[None,:]
        grad=2*residual@x/len(ids)
        return jax.vmap(update_one)(p,s,grad,lrs,decays),None
    return jax.lax.scan(step,(p,state),indices)[0]