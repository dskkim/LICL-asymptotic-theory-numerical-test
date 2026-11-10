"""Strict configuration with explicit random streams and optimizer budget."""
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def seed_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**32:
        raise ValueError(f"{name} must be an integer in [0, 2**32)")


@dataclass(frozen=True)
class Seeds:
    pool: int = 101
    dataset: int = 201
    init: int = 301
    minibatch: int = 401
    validation: int = 501
    icl: int = 601
    idg: int = 701

    def __post_init__(self):
        for name, value in asdict(self).items():
            seed_integer(value, name)
        if len(set(asdict(self).values())) != 7:
            raise ValueError("Use distinct seeds for the seven random streams")


@dataclass(frozen=True)
class ExperimentConfig:
    d: int = 30
    k: int = 15
    tau: float = 1.0
    alpha: float = 1.0
    sigma: float = 0.1
    seeds: Seeds = field(default_factory=Seeds)
    train_updates: int = 10
    batch_size: int = 90
    eval_contexts: int = 256
    eval_batch_size: int = 64
    eval_every: int = 10
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    eps_root: float = 0.0

    def __post_init__(self):
        for name in ("d", "k", "train_updates", "batch_size", "eval_contexts", "eval_batch_size", "eval_every"):
            positive_integer(getattr(self, name), name)
        for name in ("tau", "alpha", "learning_rate", "eps"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("sigma", "weight_decay", "eps_root"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        for name in ("beta1", "beta2"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be in [0,1)")
        if self.n < 1 or self.ell < 1 or self.batch_size > self.n:
            raise ValueError("n and ell must be >=1 and batch_size <= n")
        if not isinstance(self.seeds, Seeds):
            raise TypeError("seeds must be Seeds")

    @property
    def n(self):
        return int(math.floor(self.tau * self.d**2 + 0.5))

    @property
    def ell(self):
        return int(math.floor(self.alpha * self.d + 0.5))

    def resolved(self):
        return {**asdict(self), "n": self.n, "ell": self.ell,
                "kappa_actual": self.k / self.d, "tau_actual": self.n / self.d**2,
                "alpha_actual": self.ell / self.d,
                "gamma_actual": (1 + self.sigma**2) / (self.ell / self.d),
                "dtype": "float32", "rounding": "floor(value+0.5)",
                "model": "upstream_fig5_model_type_2"}


def load_config(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "seeds" in raw:
        raw["seeds"] = Seeds(**raw["seeds"])
    return ExperimentConfig(**raw)
