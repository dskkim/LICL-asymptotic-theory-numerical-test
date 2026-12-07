"""Offline Gaussian regression contexts, following Lu et al. distributions.

New implementation: explicit NumPy RNGs fix upstream FiniteSampler seed handling.
Pool shape is (k,d); each context uses one task. Query labels are never inputs.
"""
from dataclasses import dataclass
import hashlib
import numpy as np
from .config import positive_integer, seed_integer


def array_hash(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def make_task_pool(d, k, seed):
    positive_integer(d, "d")
    positive_integer(k, "k")
    seed_integer(seed, "pool_seed")
    pool = np.random.default_rng(seed).normal(size=(k, d))
    pool.setflags(write=False)
    return pool


@dataclass(frozen=True)
class Contexts:
    tokens: np.ndarray
    targets: np.ndarray
    tasks: np.ndarray
    task_indices: np.ndarray
    distribution: str
    pool_hash: str | None

    def __post_init__(self):
        n = len(self.targets)
        if self.tokens.ndim != 3 or self.tokens.shape[0] != n or self.targets.shape != (n,) or n < 1:
            raise ValueError("Expected tokens (n,ell+1,d+1) and targets (n,)")
        if self.tasks.shape != (n, self.tokens.shape[-1] - 1) or self.task_indices.shape != (n,):
            raise ValueError("Task metadata shape mismatch")
        if not np.all(self.tokens[:, -1, -1] == 0):
            raise ValueError("Query label must be masked")
        for a in (self.tokens, self.targets, self.tasks, self.task_indices):
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite data")
            a.setflags(write=False)

    def fingerprint(self):
        h = hashlib.sha256()
        for a in (self.tokens, self.targets, self.tasks, self.task_indices):
            h.update(array_hash(a).encode())
        return h.hexdigest()


def sample_contexts(*, n, ell, d, sigma, seed, pool=None, distribution="icl"):
    for name, value in (("n", n), ("ell", ell), ("d", d)):
        positive_integer(value, name)
    seed_integer(seed, "context_seed")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    if distribution not in ("train", "validation", "idg", "icl"):
        raise ValueError("Unknown distribution")
    if (distribution == "icl") != (pool is None):
        raise ValueError("ICL requires fresh tasks; all other splits require an explicit pool")
    rng = np.random.default_rng(seed)
    if pool is None:
        tasks = rng.normal(size=(n, d))
        ids = np.full(n, -1, dtype=np.int64)
        pool_digest = None
    else:
        pool = np.asarray(pool)
        if pool.ndim != 2 or pool.shape[1] != d or len(pool) < 1 or not np.isfinite(pool).all():
            raise ValueError("pool must have finite shape (k,d)")
        ids = rng.integers(len(pool), size=n)
        tasks = pool[ids].copy()
        pool_digest = array_hash(pool)
    xs = rng.normal(size=(n, ell + 1, d)) / np.sqrt(d)
    ys = np.einsum("nld,nd->nl", xs, tasks) + sigma * rng.normal(size=(n, ell + 1))
    tokens = np.concatenate((xs, ys[..., None]), axis=-1).astype(np.float32)
    targets = ys[:, -1].astype(np.float32)
    tokens[:, -1, -1] = 0
    return Contexts(tokens, targets, tasks, ids, distribution, pool_digest)


def make_splits(config):
    pool = make_task_pool(config.d, config.k, config.seeds.pool)
    common = dict(ell=config.ell, d=config.d, sigma=config.sigma)
    splits = {}
    for name, count, seed in (
        ("train", config.n, config.seeds.dataset),
        ("validation", config.eval_contexts, config.seeds.validation),
        ("icl", config.eval_contexts, config.seeds.icl),
        ("idg", config.eval_contexts, config.seeds.idg),
    ):
        splits[name] = sample_contexts(**common, n=count, seed=seed,
            pool=None if name == "icl" else pool, distribution=name)
    return pool, splits
