"""A matrix-free damped Newton step with CG and Armijo backtracking."""
import numpy as np
from scipy.optimize import OptimizeResult
from scipy.sparse.linalg import LinearOperator, cg


def damped_newton(fun, x0, args=(), jac=None, hess=None, hessp=None,
                  callback=None, maxiter=10000, gtol=1e-8, **unused):
    """SciPy custom method. fun and jac refer to the same scaled objective."""
    x = x0.copy()
    damping = 1e-3
    for iteration in range(maxiter):
        value = fun(x, *args)
        gradient = jac(x, *args)
        if np.linalg.norm(gradient, ord=np.inf) <= gtol:
            return OptimizeResult(x=x, fun=value, success=True, nit=iteration)
        matrix = hess(x, *args) if hess is not None else None
        for _ in range(12):
            def product(direction):
                curvature = matrix @ direction if matrix is not None else hessp(x, direction, *args)
                return curvature + damping * direction
            operator = LinearOperator((x.size, x.size), matvec=product, dtype=x.dtype)
            step, info = cg(operator, -gradient, rtol=1e-3, atol=0, maxiter=35)
            slope = gradient @ step
            if info >= 0 and np.isfinite(step).all() and slope < 0:
                for k in range(15):
                    length = .5**k
                    trial = x + length * step
                    if fun(trial, *args) <= value + 1e-4 * length * slope:
                        x = trial
                        if callback is not None:
                            callback(x)
                        break
                else:
                    damping *= 10
                    continue
                damping = max(1e-10, damping * (.5 if k == 0 else 2))
                break
            damping *= 10
        else:
            return OptimizeResult(x=x, fun=value, success=False, nit=iteration,
                                  message="No acceptable damped Newton step")
    return OptimizeResult(x=x, fun=fun(x, *args), success=False, nit=maxiter)
