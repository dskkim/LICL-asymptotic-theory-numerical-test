"""Explicit non-training model/gradient check. Requires JAX/Flax.

Not part of default foundation tests; no optimizer updates are performed.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from softmax_icl.model import make_model, parameter_count
    from softmax_icl._vendor.lu2025.transformerold import TransformerConfig
    d = 3
    x = jax.random.normal(jax.random.PRNGKey(19),(2,5,d+1)).at[:,-1,-1].set(0)
    model = make_model(d)
    reference = TransformerConfig(pos_emb=False,n_hidden=d,n_layers=1,n_mlp_layers=0,pure_linear_self_att=False).to_model()
    params = model.init(jax.random.PRNGKey(20),x)['params']
    a = model.apply({'params':params},x)
    b = reference.apply({'params':params},x)
    np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-6)
    assert a.shape == (2,)
    assert model.apply({'params':params},x[:1]).shape == (1,)
    loss = lambda z: jnp.mean(model.apply({'params':params},z)**2)
    grad = jax.grad(loss)(x)
    direction = jax.random.normal(jax.random.PRNGKey(21),x.shape)
    direction = direction/jnp.linalg.norm(direction)
    eps=1e-3
    numeric=(loss(x+eps*direction)-loss(x-eps*direction))/(2*eps)
    analytic=jnp.sum(grad*direction)
    np.testing.assert_allclose(numeric,analytic,rtol=0.03,atol=2e-3)
    print({'status':'model_and_input_gradient_pass','parameters':parameter_count(params)})


if __name__ == '__main__':
    main()
