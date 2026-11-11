# Why factor L2 is not Gamma ridge (constrained model)

This is an algebraic consequence of this model, not a new physical peak result.
Let c=ell/sqrt(d), D=diag(d,...,d,1), s=v_y^T r, and A=Gamma D/c. The exact constrained model has A=s Q_x K^T. Consider explicit L2 on the four trainable factors:

P=(lambda_NN/2)(||Q_x||_F^2+||K||_F^2+||v_y||^2+||r||^2).

For fixed nonzero s and A, the minimum matrix-factor sum is 2||A||_*/|s|. To see this, ||QK^T||_* <= ||Q||_F||K||_F <= (||Q||_F^2+||K||_F^2)/2; the SVD square-root factorization attains equality. Likewise the vector-factor minimum is 2|s| by Cauchy-Schwarz and the arithmetic-geometric mean inequality, attained by parallel/antiparallel vectors.

Minimizing 2N/|s|+2|s| with N=||A||_* gives |s|=sqrt(N) and total factor squared norm4sqrt(N). Hence, at a global optimum over gauge-equivalent factors, the induced penalty is

P_min(Gamma)=2 lambda_NN sqrt(||Gamma D sqrt(d)/ell||_*).

This square root of a weighted nuclear norm is not the quadratic Gamma penalty (lambda_theory/d)||Gamma||_F^2. Matching the numerical coefficients cannot make these objectives equal. The claim is about the infimum over factor representations; an incompletely balanced trained factorization can have a larger penalty. A=0 is attained by all-zero factors. The active hidden width d can represent every d by(d+1) matrix, so no additional rank restriction invalidates the construction.

Unused query-label coordinates have minimum0 and do not alter this result. It applies to the all-bias-zero, V_x=0 constrained architecture. It is not asserted as a complete induced-penalty formula for the affine unconstrained full model. It also says nothing about equivalence to AdamW decay.

The numerical SVD construction in penalty_identity.py uses random matrices only to check this identity. It never initializes a training run from a reference ridge optimum or replaces learned KQV with independent Gamma regression.