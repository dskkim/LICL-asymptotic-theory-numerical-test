"""Independent in-context regression baseline; not the pretraining theory."""
import numpy as np


def context_ridge(tokens, ridge=0.0):
    z = np.asarray(tokens, dtype=np.float64)
    if z.ndim != 3 or z.shape[1] < 2 or z.shape[2] < 2 or not np.isfinite(z).all():
        raise ValueError("Expected finite (n,ell+1,d+1) tokens")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be nonnegative")
    values = []
    for context in z:
        x, y = context[:-1, :-1], context[:-1, -1]
        if ridge == 0:
            w = np.linalg.lstsq(x, y, rcond=None)[0]
        else:
            w = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
        values.append(context[-1, :-1] @ w)
    return np.asarray(values)
