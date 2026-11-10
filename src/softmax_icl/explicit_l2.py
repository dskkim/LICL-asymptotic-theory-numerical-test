"""Explicit L2 on ALL leaves, matching the existing AdamW decay mask.
Penalty convention: (lambda_nn / 2) * sum_leaf ||theta_leaf||^2.
"""
import jax
import jax.numpy as jnp
from .query_only import apply

def squared_norm(params):
    return sum(jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(params))

def objective(params,x,y,lambda_nn):
    mse=jnp.mean((apply(params,x)-y)**2)
    penalty=.5*lambda_nn*squared_norm(params)
    return mse+penalty,(mse,penalty)

@jax.jit
def step(state,x,y,lambda_nn):
    (value,(mse,penalty)),g=jax.value_and_grad(objective,has_aux=True)(state.params,x,y,lambda_nn)
    return state.apply_gradients(grads=g),(value,mse,penalty)