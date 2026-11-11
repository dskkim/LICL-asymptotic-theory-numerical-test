import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,json
from pathlib import Path
root=Path(__file__).resolve().parents[3];rows=[]
for seed in range(5):
 A=np.random.default_rng(seed).normal(size=(30,31));u,sv,vt=np.linalg.svd(A,full_matrices=False);N=sv.sum();s=np.sqrt(N);Q=u*np.sqrt(sv/s);K=vt.T*np.sqrt(sv/s);v=np.zeros(30);r=np.zeros(30);v[0]=r[0]=np.sqrt(s);reconstructed=(v@r)*Q@K.T;norm=sum(np.sum(x*x) for x in [Q,K,v,r]);expected=4*np.sqrt(N)
 np.testing.assert_allclose(reconstructed,A,rtol=1e-10,atol=1e-12);np.testing.assert_allclose(norm,expected,rtol=1e-12)
 rows.append(dict(seed=seed,reconstruction_max=float(np.max(abs(reconstructed-A))),penalty_relative_error=float(abs(norm-expected)/expected)))
p=root/'runs/kqv_convergence_v2/penalty_identity.json';p.write_text(json.dumps(dict(random_matrix_tests=rows,training_initialization_used=False),indent=2),encoding='utf-8');print(rows)