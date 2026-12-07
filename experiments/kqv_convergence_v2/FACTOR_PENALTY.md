# Why factor L2 is not RLA (constrained model)

This is an algebraic consequence of this model, not a new physical peak result.
Let c=ell/sqrt(d), D=diag(d,...,d,1), s=v_y^T r, and A=Gamma D/c. The exact constrained model has A=s Q_x K^T. Consider explicit L2 on the four trainable factors:

P=(lambda_NN/2)(||Q_x||_F^2+||K||_F^2+||v_y||^2+||r||^2).

For fixed nonzero s and A, the minimum matrix-factor sum is 2||A||_*/|s|. To see this, ||QK^T||_* <= ||Q||_F||K||_F <= (||Q||_F^2+||K||_F^2)/2; the SVD square-root factorization attains equality. Likewise the vector-factor minimum is 2|s| by Cauchy-Schwarz and the arithmetic-geometric mean inequality, attained by parallel/antiparallel vectors.

Minimizing 2N/|s|+2|s| with N=||A||_* gives |s|=sqrt(N) and total factor squared norm4sqrt(N). Hence, at a global optimum over gauge-equivalent factors, the induced penalty is

P_min(Gamma)=2 lambda_NN sqrt(||Gamma D sqrt(d)/ell||_*).

This square root of a weighted nuclear norm is not the quadratic Gamma penalty (lambda_theory/d)||Gamma||_F^2. Matching the numerical coefficients cannot make these objectives equal. The claim is about the infimum over factor representations; an incompletely balanced trained factorization can have a larger penalty. A=0 is attained by all-zero factors. The active hidden width d can represent every d by(d+1) matrix, so no additional rank restriction invalidates the construction.

Unused query-label coordinates have minimum0 and do not alter this result. It applies to the all-bias-zero, V_x=0 constrained architecture. It is not asserted as a complete induced-penalty formula for the affine unconstrained full model. It also says nothing about equivalence to AdamW decay.

The numerical SVD construction in penalty_identity.py uses random matrices only to check this identity. It never initializes a training run from a reference ridge optimum or replaces learned KQV with independent Gamma regression.

At the existing direct-ridge solutions, averaging over2 pools x4 datasets, lambda_NN=1e-6 gives the following ratios. These are theoretical minimum factor penalties at the same fixed Gamma, not measured penalties of arbitrary unbalanced trained factors:

| tau | P_factor_min / P_reduced_linear_attention | gradient norm ratio | gradient cosine |
|---|---:|---:|---:|
|0.5|0.04854|0.01452|0.8364|
|0.7|0.01638|0.00523|0.7820|
|1.0|0.00317|0.00112|0.7082|

Different magnitudes and directions make a single numerical lambda mapping insufficient. This does not establish which discrepancy dominates the original unconstrained full model. penalty_at_same_RLA.csv preserves per-dataset values and singular-value checks. No coefficient sweep was performed.
