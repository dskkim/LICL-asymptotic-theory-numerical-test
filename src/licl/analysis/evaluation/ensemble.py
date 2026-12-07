import numpy as np

def decomposition(pred,target):
    f=np.asarray(pred,dtype=np.float64);y=np.asarray(target,dtype=np.float64)
    if f.ndim!=2 or f.shape[1]!=len(y) or len(f)<2:raise ValueError('Need R>=2 common-context predictions')
    e0=np.mean((f.mean(0)-y)**2);e1=np.mean((f-f.mean(0))**2);eq=np.mean((f-y)**2)
    np.testing.assert_allclose(eq,e0+e1,rtol=1e-12,atol=1e-12)
    R=len(f)
    return dict(EQ=float(eq),E0=float(e0),E1=float(e1),E1_unbiased=float(e1*R/(R-1)),E0_corrected=float(e0-e1/(R-1)),R=R)

def pooled_decomposition(pred,targets):
    # Never merge pool and dataset axes. Shape B,R,M and B,M.
    per=[decomposition(f,y) for f,y in zip(pred,targets)]
    return per,{k:float(np.mean([v[k] for v in per])) for k in ['EQ','E0','E1']}

def pool_bootstrap(values,seed=20261124,repeats=10000):
 a=np.asarray(values,float)
 if len(a)<4:raise ValueError("At least four pools required for reported bootstrap")
 rng=np.random.default_rng(seed);means=a[rng.integers(len(a),size=(repeats,len(a)))].mean(axis=1)
 return np.quantile(means,[.025,.975])
