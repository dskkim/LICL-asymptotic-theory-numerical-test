"""Search theory peak heights at fixed d/kappa/noise; no model training."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,json,csv,time
import numpy as np
from scipy.optimize import minimize_scalar,brentq
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
from licl.analysis.theory.asymptotic import theory
from licl.analysis.theory.vectorized import curve_array
OUT=ROOT/'results/tables/theory_peak_search_20261124';OUT.mkdir(parents=True,exist_ok=True)
D=30;SIGMA=.3;KAPPA=.5;ELLS=[3270,4905,6540,9810,13080,19620,26160]
TAUS=np.linspace(.2,1.5,1301);LAMBDAS=np.unique(np.r_[np.logspace(-7,-2,81),3e-5])

def characterize(ell,lam):
 gamma=D*(1+SIGMA**2)/ell;y=curve_array(TAUS,lam,gamma,KAPPA,SIGMA)['idg_E1']
 ii=np.where((y[1:-1]>y[:-2])&(y[1:-1]>y[2:]))[0]+1
 first=[i for i in ii if .3<TAUS[i]<.7];second=[i for i in ii if .8<TAUS[i]<1.3]
 r=dict(ell=int(ell),gamma=gamma,lambda_theory=float(lam),two_peaks=bool(first and second),local_maxima_count=len(ii))
 if not r['two_peaks']:return r
 def refine(i):
  f=minimize_scalar(lambda t:-theory(t,lam,gamma,KAPPA,SIGMA)['idg_E1'],bounds=(TAUS[i-1],TAUS[i+1]),method='bounded',options={'xatol':1e-11});return float(f.x),float(-f.fun)
 t1,h1=refine(max(first,key=lambda i:y[i]));t2,h2=refine(max(second,key=lambda i:y[i]));v=minimize_scalar(lambda t:theory(t,lam,gamma,KAPPA,SIGMA)['idg_E1'],bounds=(t1,t2),method='bounded',options={'xatol':1e-10})
 r.update(tau_crossover=t1,height_crossover=h1,tau_interpolation=t2,height_interpolation=h2,ratio=h1/h2,tau_valley=float(v.x),height_valley=float(v.fun),prominence_crossover=(h1-v.fun)/h1,prominence_interpolation=(h2-v.fun)/h2,training_context_generation_relative_B4R4=.25*ell/3270)
 return r

def main():
 start=time.time();rows=[characterize(e,l) for e in ELLS for l in LAMBDAS]
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with (OUT/'grid.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 balanced=[]
 for ell in ELLS:
  a=[r for r in rows if r['ell']==ell and r['two_peaks']]
  for left,right in zip(a[:-1],a[1:]):
   if (left['ratio']-1)*(right['ratio']-1)<=0:
    root=brentq(lambda loglam:characterize(ell,np.exp(loglam))['ratio']-1,np.log(left['lambda_theory']),np.log(right['lambda_theory']),xtol=1e-9)
    balanced.append(characterize(ell,np.exp(root)));break
 baseline=characterize(3270,3e-5)
 (OUT/'summary.json').write_text(json.dumps(dict(baseline=baseline,equal_peak_candidates=balanced,grid_combinations=len(rows),elapsed_seconds=time.time()-start,parameters=dict(d=D,kappa=KAPPA,sigma=SIGMA),warning='Asymptotic peak heights only; no numerical model or B/R uncertainty forecast.'),indent=2))
 print(json.dumps(dict(baseline=baseline,equal_peak_candidates=balanced),indent=2))
if __name__=='__main__':main()
