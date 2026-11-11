"""Independent local perturbation/reoptimization certificate, not extra datasets."""
from variable_projection import *
def certify(jd,n,variant,seed=301,pool=0,dataset=0):
 jd=Path(jd);t=FullTask(n,pool,dataset,variant);old=json.loads((jd/'status.json').read_text());v0=load(jd/'latest.npz')['full_parameters'];c=Conditional(t);x0=v0[c.free];val,g,v0,gg=c.evaluate(x0);base,p0=t.metrics(v0[t.mask],0,0);records=[]
 if base['gradient_relative_to_penalty']>=1e-3:return False
 for j in range(2):
  rng=np.random.default_rng(991201+j);delta=rng.normal(size=len(x0));delta*=1e-3*np.linalg.norm(x0)/np.linalg.norm(delta);start=time.monotonic();cc=Conditional(t);res=minimize(cc.fun,x0+delta,jac=True,method='L-BFGS-B',options=dict(maxiter=250,maxcor=30,maxls=40,gtol=1e-7,ftol=1e-15));_,_,v,gg=cc.evaluate(res.x);rr,pp=t.metrics(v[t.mask],int(res.nit),time.monotonic()-start,p0);rr.update(objective_relative_difference=abs(rr['objective']-base['objective'])/base['objective'],solver_message=str(res.message));records.append(rr);save_npz(jd/f'certificate_perturb{j}.npz',full_parameters=v,**pp);save_json(jd/'certificate_progress.json',records);print('CERTIFY',variant,n,j,rr['gradient_relative_to_penalty'],rr['icl_prediction_change_RMS'],rr['idg_prediction_change_RMS'],flush=True)
 passed=all(r['gradient_relative_to_penalty']<1e-3 and r['objective_relative_difference']<1e-7 and max(r[s+'_prediction_change_RMS'] for s in ['icl','idg'])<1e-5 for r in records)
 save_json(jd/'independent_certificate.json',dict(passed=passed,baseline=base,perturbation_relative_norm=1e-3,checks=records,note='Local robustness, not global optimality or independent initialization'))
 if passed:
  if not (jd/'pre_certificate_status.json').exists():save_json(jd/'pre_certificate_status.json',old)
  old.update(converged=True,state='stationary_independently_certified',certificate='independent_certificate.json');save_json(jd/'status.json',old)
 return passed
if __name__=='__main__':certify(NEW/'varpro_both_n450_seed301',450,'both')
