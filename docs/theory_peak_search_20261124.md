# Theory-only peak balance search (2026-11-24)

Fixed d=30, kappa=0.5, sigma=0.3. gamma=d(1+sigma^2)/ell=32.7/ell. Searched 574 combinations: ell=3270,4905,6540,9810,13080,19620,26160 and 82 positive lambda values spanning 1e-7..1e-2. Tau grid .2..1.5 with .001 spacing, local maxima detected first, then scalar refinement. Candidate windows .3.. .7 and .8..1.3 classify detected maxima; boundaries are not counted as peaks. A ratio of one is a theory-design criterion, not a criterion for selecting numerical model realizations.

Baseline ell3270/lambda3e-5: peak heights .5441 and1.2247, ratio.4443; valley.4182. Merely increasing lambda to1.6e-4 makes the heights .5396/.5441 by suppressing interpolation, but does not strengthen crossover or distinguish tau.4/.5 better.

Useful rounded candidates:
- ell6540, gamma.005, lambda4e-5: peaks .7137/.7401 (ratio.9643); valley.4160; tau .5018/.9818. E1(.5)-E1(.4)=.2562.
- ell9810, gamma1/300, lambda2e-5: peaks .8508/.8447 (ratio1.0072); valley.4207; tau .5012/.9866. E1(.5)-E1(.4)=.3766, versus baseline.1225. Recommended theory reference for a stronger crossover contrast.
- ell13080, gamma.0025, lambda1.1e-5: peaks .9680/.9793; valley.4242. More pronounced, but longer context.

B=4,R=4 yields16 models per tau instead of64. At fixed tau grid and n, training-context token generation scales approximately BR*ell; ell9810 gives .25*3=.75 of the previous B8/R8 training-token volume. Shared evaluation contexts scale with B*M*ell, not BR*ell, giving .5*3=1.5 of previous evaluation-token volume at unchanged M. Cached G,q dimensions and per-update matrix dimensions do not grow with ell; attention scaling/conditioning can still change convergence time. No wall-time guarantee and no guarantee that B4/R4 resolves peaks statistically. Use paired tau contrasts and add pools/datasets as needed.

Validation: independent MP spectral quadrature incl. zero atom and Brent root at65 candidate/baseline points; maximum absolute difference4.42e-11 over xi/E0/E1 quantities. Vectorized implementation matched original scalar implementation exactly at these points. Curves, grid, selected candidates and validation JSON in results/tables/theory_peak_search_20261124; PNG/PDF in corresponding figures directory. ICL curves also saved; two ICL peaks are not required.

Only theory calculations were performed. Existing full-model training and hourly monitoring remain paused. lambda_theory is Gamma-ridge and does not specify an equivalent full-model factor-L2. Before a new numerical study, update ell and model attention scales together; same seeds/pools and nested sample reuse should be preserved within the new condition. No empirical result is guaranteed to match these peaks.
