"""Variable projection over Q in the bias-free full KQV model."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from licl.model.bias_free import full_grad


class ConditionalQuery:
    def __init__(self, G, q, y, c, lam):
        if lam <= 0:
            raise ValueError("Conditional Q requires positive factor L2")
        self.G, self.q, self.y = G, q, y
        self.c, self.lam = c, lam
        self.m = q.shape[1]
        self.shift = len(y) * lam / 2
        self.cache = None

    def unpack(self, x):
        return x[:-self.m].reshape(self.m, self.m), x[-self.m:]

    def design(self, right):
        return (self.c * self.q[:, :, None] * right[:, None, :]).reshape(len(self.y), -1)

    def evaluate(self, x):
        if self.cache is not None and np.array_equal(x, self.cache[0]):
            return self.cache[1]
        K, v = self.unpack(x)
        F = self.design((self.G @ v) @ K)
        dual = len(self.y) < K.size
        gram = F @ F.T if dual else F.T @ F
        gram.flat[::len(gram)+1] += self.shift
        factor = cho_factor(gram)
        coeff = cho_solve(factor, self.y if dual else F.T @ self.y)
        Q = (F.T @ coeff if dual else coeff).reshape(K.shape)
        obj, grad = full_grad(Q, K, v, self.G, self.q, self.y, self.c, self.lam)
        result = (obj, grad[Q.size:], Q, K.copy(), v.copy(), grad)
        self.cache = (x.copy(), result, F, factor, coeff, dual)
        return result

    def fun(self, x):
        obj, grad = self.evaluate(x)[:2]
        return obj / self.lam, grad / self.lam

    def hp(self, x, direction):
        """Differentiate Q stationarity and propagate dQ into the outer gradient."""
        _, _, Q, K, v, _ = self.evaluate(x)
        _, _, F, factor, coeff, dual = self.cache
        dK, dv = self.unpack(direction)
        right, dright = self.G @ v, self.G @ dv
        dF = self.design(dright @ K + right @ dK)
        residual = F @ Q.ravel() - self.y
        if dual:
            dcoeff = cho_solve(factor, -(dF @ Q.ravel() + F @ (dF.T @ coeff)))
            dQ = dF.T @ coeff + F.T @ dcoeff
        else:
            dQ = cho_solve(factor, -(dF.T @ residual + F.T @ (dF @ coeff)))
        dresidual = dF @ Q.ravel() + F @ dQ
        left, dleft = self.q @ Q, self.q @ dQ.reshape(Q.shape)
        weight = 2 * self.c / len(self.y)
        weighted = residual[:, None] * left
        dweighted = dresidual[:, None] * left + residual[:, None] * dleft
        hk = weight * (dright.T @ weighted + right.T @ dweighted)
        hv = weight * np.einsum("nij,ni->j", self.G, dweighted @ K.T + weighted @ dK.T)
        return np.r_[hk.ravel(), hv] / self.lam + direction
