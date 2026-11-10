"""MSE is not half-MSE; aggregate contexts, not equally weighted batches."""
import numpy as np
from .config import positive_integer


def regression_metrics(targets, predictions):
    y = np.asarray(targets, dtype=np.float64)
    f = np.asarray(predictions, dtype=np.float64)
    if y.ndim != 1 or y.shape != f.shape or y.size == 0:
        raise ValueError("Expected equal nonempty vectors; broadcasting is forbidden")
    if not np.isfinite(y).all() or not np.isfinite(f).all():
        raise ValueError("Nonfinite target/prediction")
    residual = y - f
    sq = residual**2
    return {"n_contexts": int(y.size), "mse": float(sq.mean()),
            "mse_mc_se": float(sq.std(ddof=1) / np.sqrt(y.size)) if y.size > 1 else None,
            "residual_mean": float(residual.mean()),
            "residual_rmse": float(np.sqrt(sq.mean())),
            "residual_max_abs": float(np.abs(residual).max())}


def predict_batched(predict, tokens, batch_size):
    positive_integer(batch_size, "batch_size")
    if len(tokens) == 0:
        raise ValueError("Empty context batch")
    outputs = []
    for start in range(0, len(tokens), batch_size):
        batch = tokens[start:start + batch_size]
        out = np.asarray(predict(batch))
        if out.shape != (len(batch),):
            raise ValueError("Predictor must return shape (batch,), including batch=1")
        outputs.append(out)
    return np.concatenate(outputs)


def evaluate(predict, contexts, batch_size):
    pred = predict_batched(predict, contexts.tokens, batch_size)
    result = regression_metrics(contexts.targets, pred)
    result["distribution"] = contexts.distribution
    # MC SE is conditional on the fitted model/pool, not a training-run uncertainty.
    return result, pred
