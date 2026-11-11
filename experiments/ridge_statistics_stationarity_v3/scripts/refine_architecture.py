"""One stricter numerical refinement after a failed local certificate."""
from variable_projection import *
from certify_stationarity import certify
import shutil,argparse

def refine(pool,dataset,variant,strict=False):
 jd=NEW/(f'varpro_C_{variant}_n630_seed301'+(f'_pool{pool}_data{dataset}' if pool or dataset else ''))
 cert=json.loads((jd/'independent_certificate.json').read_text());assert not cert['passed']
 backup=jd/('before_precision_refinement_strict' if strict else 'before_precision_refinement');assert not backup.exists(),'Do not silently repeat refinement';backup.mkdir()
 for name in ['latest.npz','status.json','predictions.npz','history.json','independent_certificate.json','certificate_progress.json']:
  if (jd/name).exists():shutil.copy2(jd/name,backup/name)
 z=dict(load(jd/'latest.npz'));z['stable']=np.array(0);save_npz(jd/'latest.npz',**z)
 fit(variant,301,1000,n=630,tag='_C',pool=pool,dataset=dataset,cpus=(4,5) if pool==0 else (6,7),optimizer_gtol=1e-8,require_optimizer_gtol=strict)
 passed=certify(jd,630,variant,pool=pool,dataset=dataset)
 if not passed:
  s=json.loads((jd/'status.json').read_text());s.update(converged=False,state='independent_certificate_failed_after_precision_refinement');save_json(jd/'status.json',s)
 save_json(jd/'precision_refinement.json',dict(passed=passed,optimizer_gtol_before=1e-6,optimizer_gtol_after=1e-8,prediction_RMS_tolerance_unchanged=1e-5,objective_unchanged=True,backup=str(backup)))
 return passed
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pool',type=int,required=True);p.add_argument('--dataset',type=int,required=True);p.add_argument('--variant',required=True);a=p.parse_args();refine(a.pool,a.dataset,a.variant)
