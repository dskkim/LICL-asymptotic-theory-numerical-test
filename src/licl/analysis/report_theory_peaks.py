"""Independent quadrature verification and figures for the theory-only search."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from pathlib import Path
import sys,json,csv
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'src'))
from licl.analysis.theory.asymptotic import theory
from licl.analysis.theory.vectorized import curve_array
from search_theory_peaks import characterize,OUT,TAUS
FIG=ROOT/'results/figures/theory_peak_search_20261124';FIG.mkdir(parents=True,exist_ok=True)
CANDIDATES=[('Previous',3270,3e-5),('Ridge change only',3270,1.6e-4),('2x context',6540,4e-5),('3x context',9810,2e-5),('4x context',13080,1.1e-5)]

def independent(tau,lam,gamma):
 a=2.;low=(1-np.sqrt(a))**2;high=(1+np.sqrt(a))**2
 def mp(z,power):
  def integrand(t):
   x=(high+low)/2+(high-low)/2*np.cos(t)
   return ((high-low)/2)**2*np.sin(t)**2/(2*np.pi*a*x*(x+z)**power)
  return .5/z**power+quad(integrand,0,np.pi,epsabs=1e-10,epsrel=1e-11)[0]
 def eq(x):return (tau-1)*x+x*x*mp(gamma+x,1)-tau*lam
 xi=brentq(eq,1e-15,10,xtol=1e-15);z=gamma+xi;v=mp(z,1);dv=-mp(z,2);B=1-2*z*v-z*z*dv;A=.09+z-z*z*v-xi*B;ce=A/(tau-1+2*xi*v+xi*xi*dv)
 return dict(xi=xi,icl_E0=.09-1+2*z*v+(1+gamma)*B,idg_E0=A,icl_E1=ce*(1+gamma)*(v+xi*dv),idg_E1=ce*(1-2*xi*v-xi*xi*dv))

def main():
 worst=0.;vecworst=0.;rows=[];curves=[];selected=[]
 for label,ell,lam in CANDIDATES:
  gamma=32.7/ell;r=characterize(ell,lam);r['label']=label
  for t in [.4,.5,.6,.7,1.,1.1]:r[f'E1_tau_{t}']=theory(t,lam,gamma,.5,.3)['idg_E1']
  r['contrast_05_minus_04']=r['E1_tau_0.5']-r['E1_tau_0.4'];selected.append(r)
  for t in sorted(set([.3,.4,.45,.5,.55,.7,.9,.95,1.,1.05,1.2,r['tau_crossover'],r['tau_interpolation']])):
   a=theory(t,lam,gamma,.5,.3);b=independent(t,lam,gamma);c=curve_array(np.array([t]),lam,gamma,.5,.3)
   np.testing.assert_allclose(list(a.values()),list(b.values()),rtol=2e-8,atol=2e-10)
   np.testing.assert_allclose(list(a.values()),[c[k][0] for k in a],rtol=1e-12,atol=1e-12)
   worst=max(worst,max(abs(a[k]-b[k]) for k in a));vecworst=max(vecworst,max(abs(a[k]-c[k][0]) for k in a))
  z=curve_array(TAUS,lam,gamma,.5,.3);curves.append(z)
  rows.extend(dict(label=label,ell=ell,lambda_theory=lam,gamma=gamma,tau=float(t),**{k:float(v[i]) for k,v in z.items()}) for i,t in enumerate(TAUS))
 for name,data in [('selected',selected),('curves',rows)]:
  with (OUT/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
 validation=dict(passed=True,independent_method='MP spectral quadrature incl. zero atom + Brent xi root',points=65,max_absolute_difference=worst,vectorized_max_absolute_difference=vecworst)
 (OUT/'validation.json').write_text(json.dumps(validation,indent=2))
 colors=['#222222','#999999','#1976b9','#d56c16','#279866']
 fig,axs=plt.subplots(1,2,figsize=(12.8,4.9),gridspec_kw={'width_ratios':[1.5,1]})
 for r,z,col in zip(selected,curves,colors):
  label=f"ell={r['ell']}, lambda={r['lambda_theory']:.1e}"
  for ax in axs:ax.plot(TAUS,z['idg_E1'],color=col,lw=2,ls='--' if r['label']=='Ridge change only' else '-',label=label)
 axs[0].set(xlim=(.25,1.25),ylim=(0,1.35),xlabel='tau = n / d^2',ylabel='IDG fluctuation error E1',title='Asymptotic reference: two peak heights')
 axs[1].set(xlim=(.35,.65),ylim=(.3,1.1),xlabel='tau = n / d^2',ylabel='IDG fluctuation error E1',title='Crossover neighborhood')
 for ax in axs:
  for t in [.5,1.]:ax.axvline(t,color='.7',ls=':',lw=1)
  ax.grid(alpha=.18)
 axs[0].legend(fontsize=8,loc='lower center',ncol=2);fig.suptitle('d=30, kappa=0.5, sigma=0.3; gamma=d(1+sigma^2)/ell',fontsize=12)
 fig.text(.5,.01,'Theory only: no full-model training. B and R do not enter these curves. Lambda is reduced linear attention, not factor-L2.',ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.035,1,.96))
 for ext in ['png','pdf']:fig.savefig(FIG/f'idg_candidates.{ext}',dpi=170)
 plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4.6))
 for r,z,col in zip(selected,curves,colors):ax.plot(TAUS,z['icl_E1'],color=col,label=f"ell={r['ell']}, lambda={r['lambda_theory']:.1e}")
 ax.set(xlim=(.25,1.25),xlabel='tau',ylabel='ICL E1',title='ICL reference (two peaks are not required)');ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(FIG/f'icl_candidates.{ext}',dpi=160)
 print(json.dumps(dict(validation=validation,candidates=selected),indent=2))
if __name__=='__main__':main()
