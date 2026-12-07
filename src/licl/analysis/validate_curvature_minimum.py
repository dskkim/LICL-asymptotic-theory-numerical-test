from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from diagnose_effective_curvature import *
psutil.Process().cpu_affinity([2,3]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
st=Study(ROOT,ROOT/'configs/ell9810_b4r4.json');out=st.run/'curvature_diagnostic_v1';rows=[]
for rec in json.loads((out/'summary.json').read_text()):
 key=rec['job'];z=st.load(st.run/'data'/f'{key}.npz');opt,_=st.setup('affine_full',z);x=st.load(out/key/'frozen.npz')['x'];H=reduced_hessian(opt,x);ev,U=eigh(H,subset_by_index=[0,0],check_finite=False);d=U[:,0];checks=[]
 for eps in [1e-3,1e-4,1e-5]:
  fd=(opt.evaluate(x+eps*d)[1]-opt.evaluate(x-eps*d)[1])/(2*eps);checks.append({'eps':eps,'directional_curvature':float(d@fd)})
 rows.append({'job':key,'min_eigenvalue':float(ev[0]),'checks':checks})
save_json(out/'minimum_mode_validation.json',rows);print(json.dumps(rows))
