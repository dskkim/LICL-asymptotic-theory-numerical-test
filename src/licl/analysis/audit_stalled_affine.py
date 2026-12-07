"""Read-only screening for completely stationary uncertified affine checkpoints.
A candidate requires >=2 separate fits, both optimizer methods, zero callbacks,
and identical objective/gradient/parameter norm for >=120 seconds.
Candidates require a frozen-checkpoint retry before replacement; no mutation here.
"""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3]
def inspect(job):
 records=[];fits=0
 for p in (job/'baseline').glob('history*.json'):
  try:rows=json.loads(p.read_text())
  except (ValueError,OSError):continue
  if rows:fits+=1;records.extend(rows)
 records=sorted({r['updated']:r for r in records}.values(),key=lambda r:r['updated'])
 if not records:return dict(job=job.name,candidate=False,reason='no_history')
 last=records[-1];keys=['objective','gradient_norm','gradient_relative','parameter_norm'];tail=[]
 for r in reversed(records):
  if r.get('iterations',-1)!=0 or any(r.get(k)!=last.get(k) for k in keys):break
  tail.append(r)
 span=last['updated']-tail[-1]['updated'] if tail else 0
 methods={r.get('phase') for r in tail};starts=sum(r.get('phase')=='initial' for r in tail)
 return dict(job=job.name,candidate=span>=120 and starts>=2 and {'L-BFGS-B','trust-krylov'}<=methods,unchanged_seconds=span,zero_update_records=len(tail),separate_starts=starts,latest_gradient_relative=last['gradient_relative'],latest_updated=last['updated'])
if __name__=='__main__':
 root=ROOT/'runs/ell9810_b4r4_v1/affine_full'
 print(json.dumps([inspect(p) for p in sorted(root.glob('n*')) if p.is_dir() and not (p/'accepted.json').exists() and not (p/'discarded_by_user.json').exists()],indent=2))
