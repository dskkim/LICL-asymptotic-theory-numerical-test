"""Lazy adapter to the byte-for-byte upstream Fig.5B model.

No PyTorch port or simplified attention. Preserve both residual/LayerNorm paths.
"""
from .config import positive_integer


def make_model(d):
    positive_integer(d, "d")
    try:
        from ._vendor.lu2025.transformerold import TransformerConfig
    except ModuleNotFoundError as exc:
        raise RuntimeError("Model requires JAX and Flax; see environments/README.md") from exc
    return TransformerConfig(pos_emb=False, n_hidden=d, n_layers=1,
        n_mlp_layers=0, pure_linear_self_att=False, n_heads=1, n_out=1,
        return_final_logits_only=True).to_model()


def parameter_count(params):
    import jax
    return sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
