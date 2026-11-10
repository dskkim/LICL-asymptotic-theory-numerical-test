"""Fixed-dataset training by explicit optimizer updates (never called on import).

New loop; does not import upstream trainminiold or Unix-specific entrypoints.
No test data enters optimization or checkpoint selection. No early stopping yet.
"""
import numpy as np
from .model import make_model
from .evaluation import evaluate


def fit(config, train, validation):
    import jax
    import jax.numpy as jnp
    import optax
    from flax.training.train_state import TrainState
    if train.distribution != "train" or validation.distribution != "validation":
        raise ValueError("fit accepts only training and validation splits")
    if len(train.targets) != config.n or train.pool_hash != validation.pool_hash:
        raise ValueError("Training size or validation pool mismatch")
    model = make_model(config.d)
    params = model.init(jax.random.PRNGKey(config.seeds.init), jnp.asarray(train.tokens[:1]))["params"]
    tx = optax.adamw(learning_rate=config.learning_rate, b1=config.beta1,
        b2=config.beta2, eps=config.eps, eps_root=config.eps_root,
        weight_decay=config.weight_decay)
    state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)

    @jax.jit
    def update(state, x, y):
        def loss(params):
            pred = state.apply_fn({"params": params}, x)
            return jnp.mean((pred - y)**2)
        value, grads = jax.value_and_grad(loss)(state.params)
        return state.apply_gradients(grads=grads), value

    rng = np.random.default_rng(config.seeds.minibatch)
    history = []
    for step in range(1, config.train_updates + 1):
        ids = rng.choice(config.n, config.batch_size, replace=False)
        state, loss = update(state, jnp.asarray(train.tokens[ids]), jnp.asarray(train.targets[ids]))
        if not np.isfinite(float(loss)):
            raise FloatingPointError(f"Nonfinite loss at update {step}")
        if step % config.eval_every == 0 or step == config.train_updates:
            predict = lambda x: state.apply_fn({"params": state.params}, jnp.asarray(x))
            tr, _ = evaluate(predict, train, config.eval_batch_size)
            val, _ = evaluate(predict, validation, config.eval_batch_size)
            history.append({"update": step, "train_mse": tr["mse"], "validation_mse": val["mse"]})
    return state, history
