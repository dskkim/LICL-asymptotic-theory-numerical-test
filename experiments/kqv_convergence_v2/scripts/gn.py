"""Undamped joint-factor Gauss-Newton with Armijo globalization.
Solves J_res delta=-res (minimum norm), then line searches the actual KQV loss.
No reference RLA matrix is an optimizer input; initial KQV is the original random seed.
"""
from core import *
from scipy.linalg import lstsq

def gn(t,seed,jd,maxiter=200,balance=False):
 jd=Path(jd)
 if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text()).get('converged'):return json.loads((jd/'status.json').read_text())
 v=initial(seed);hist=[];offset=0.;first=0
 if (jd/'latest.npz').exists():v=load(jd/'latest.npz')['parameters'];hist=json.loads((jd/'history.json').read_text());offset=hist[-1]['seconds'];first=hist[-1]['iteration']
 start=time.monotonic();reason='iteration_safeguard'
 if not hist:hist=[t.metrics(v,0,0.)]
 for it in range(first+1,maxiter+1):
  res=t.R@rla_weights(v)-t.target;jr=t.R@jacobian(v);gram=jr@jr.T;method='dual_cholesky'
  try:
   delta=-jr.T@cho_solve(cho_factor(gram),res)
   if np.linalg.norm(jr@delta+res)>1e-5*max(np.linalg.norm(res),1e-15):raise np.linalg.LinAlgError()
  except np.linalg.LinAlgError:delta=lstsq(jr,-res,lapack_driver='gelsy')[0];method='pivoted_QR'
  slope=float(2*res@(jr@delta));old=float(res@res);alpha=1.;accepted=False
  for trial in range(50):
   new=v+alpha*delta;rr=t.R@rla_weights(new)-t.target
   if float(rr@rr)<=old+1e-4*alpha*slope and np.all(np.isfinite(new)):accepted=True;v=new;break
   alpha*=.5
  gauge_error=0.
  if balance and accepted:
   before=rla_weights(v);q,k,vy,readout=unpack(v);u,sv,vt=np.linalg.svd(q@k.T,full_matrices=False);v[:900]=(u*np.sqrt(sv)).ravel();v[900:1830]=(vt.T*np.sqrt(sv)).ravel();gauge_error=float(np.linalg.norm(rla_weights(v)-before)/max(np.linalg.norm(before),1e-300));assert gauge_error<1e-10
  rec=t.metrics(v,it,offset+time.monotonic()-start);rec.update(gauge_balanced=balance,gauge_error=gauge_error,step_length=alpha,linear_solver=method,linearized_residual_relative=float(np.linalg.norm(jr@delta+res)/max(np.linalg.norm(res),1e-300)),backtracks=trial);hist.append(rec);t.save(jd,v,hist,'running')
  print(jd.name,it,rec['relative_objective_gap'],rec['gamma_relative_error'],alpha,flush=True)
  if t.passed(rec):reason='converged';break
  if not accepted:reason='line_search_failed';break
 t.save(jd,v,hist,reason);return json.loads((jd/'status.json').read_text())
if __name__=='__main__':
 t=Task()
 for seed in [301,302,303]:print(gn(t,seed,RUN/f'A_gn_seed{seed}'),flush=True)