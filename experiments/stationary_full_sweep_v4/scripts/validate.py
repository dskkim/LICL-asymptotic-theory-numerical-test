"""Adapter regression checks; no training of existing converged models."""
from support import *
import psutil
psutil.Process().cpu_affinity(CFG['cpus'])
t=Task(630,0,0,'full');old=OldTask(630,0,0,'full');assert t.hash==old.hash
v,_=vp.init_full(301);a=t.metrics(v,0,0);b=old.metrics(v,0,0)
assert a[0]==b[0]
for sp in a[1]:np.testing.assert_array_equal(a[1][sp],b[1][sp])
c=Conditional(t);base=BaseConditional(old);x=v[c.free];aa=c.evaluate(x);bb=base.evaluate(x)
for a,b in zip(aa,bb):np.testing.assert_allclose(a,b,rtol=1e-13,atol=1e-13)
reused=[]
for n in [450,630,900]:
 tt=Task(n,0,0,'full');p=source(n,0,0);rec=validate_endpoint(p,tt);reused.append(dict(n=n,source=str(p),gradient_relative=rec['gradient_relative_to_penalty']))
# Immutable old convergence evidence and dependency sources are fingerprinted.
files=[ROOT/'experiments/kqv_convergence_v2/scripts/core.py',ROOT/'experiments/kqv_convergence_v2/scripts/architecture.py',ROOT/'experiments/full_linear_fig5a/src/model.py',ROOT/'experiments/full_linear_fig5a/src/main_support.py',ROOT/'src/softmax_icl/data.py']+list((ROOT/'experiments/ridge_statistics_stationarity_v3/scripts').glob('*.py'))+list((EXP/'scripts').glob('*.py'))
save_json(RUN/'validation.json',dict(passed=True,adapter='identical forward, metrics, conditional objective and gradients',reuse=reused,source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},numpy=np.__version__,python=sys.version,cpu_affinity=psutil.Process().cpu_affinity()))
print('ADAPTER VALIDATION PASSED',flush=True)
