"""Lossless, content-addressed parameter snapshots; no training or normalization."""
from pathlib import Path
import json, hashlib, shutil
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/stationary_full_sweep_v4'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def archive():
 cfg=json.loads((EXP/'config.json').read_text(encoding='utf-8-sig'))
 d=cfg['d']; h=d; a=d+2; block=a*h; records=[]
 for marker in sorted((RUN/'jobs').glob('*/accepted.json')):
  accepted=json.loads(marker.read_text(encoding='utf-8-sig')); src=Path(accepted['source']); checkpoint=src/'latest.npz'
  digest=sha(checkpoint); dst=RUN/'parameter_archive'/marker.parent.name/digest
  dst.mkdir(parents=True,exist_ok=True)
  with np.load(checkpoint,allow_pickle=False) as z: v=z['full_parameters'].copy()
  assert v.size==3*block+h+1 and np.isfinite(v).all()
  Q,K,V=[v[i*block:(i+1)*block].reshape(a,h) for i in range(3)]
  r=v[3*block:3*block+h]; bias=v[-1]; T=Q@K.T; w=V@r
  # Exact architecture mask ('both'): value x rows and all affine biases zero.
  mask=np.ones(v.size,dtype=bool)
  for start in [0,block,2*block]: mask[start+(d+1)*h:start+block]=False
  mask[2*block:2*block+d*h]=False; mask[-1]=False
  out=dst/'parameters.npz'
  if not out.exists():
   np.savez_compressed(out,full_parameters=v,Q_augmented=Q,K_augmented=K,V_augmented=V,
    readout=r,readout_bias=bias,Q_kernel=Q[:d+1],K_kernel=K[:d+1],V_kernel=V[:d+1],
    Q_bias=Q[-1],K_bias=K[-1],V_bias=V[-1],QK_transpose=T,V_readout=w,
    effective_tensor=np.einsum('ij,k->ijk',T,w),H_only_active_mask=mask,
    attention_scale=(cfg['ell']+1)/np.sqrt(d))
  with np.load(out,allow_pickle=False) as z:
   np.testing.assert_array_equal(z['full_parameters'],v)
   rebuilt=np.r_[z['Q_augmented'].ravel(),z['K_augmented'].ravel(),z['V_augmented'].ravel(),z['readout'],z['readout_bias']]
   np.testing.assert_array_equal(rebuilt,v)
  for source,name in [(checkpoint,'checkpoint.npz'),(marker,'accepted.json'),(marker.parent/'inputs.json','inputs.json'),(marker.parent/'ridge.npz','ridge.npz'),(src/'predictions.npz','predictions.npz'),(src/'status.json','status.json'),(src/'dual_acceptance.json','dual_acceptance.json'),(src/'trust_certificate.json','trust_certificate.json'),(EXP/'config.json','config.json')]:
   if source.exists() and not (dst/name).exists(): shutil.copy2(source,dst/name)
  row=dict(job=marker.parent.name,source=str(src),archive=str(dst),checkpoint_sha256=digest,parameter_archive_sha256=sha(out),n=accepted['n'],pool=accepted['pool'],dataset=accepted['dataset'],seed=accepted['seed'])
  (dst/'manifest.json').write_text(json.dumps(row,indent=2),encoding='utf-8');records.append(row)
 dest=RUN/'parameter_archive';dest.mkdir(exist_ok=True)
 (dest/'index.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
 print(f'Parameter archives verified: {len(records)}',flush=True)
 return records
if __name__=='__main__': archive()
