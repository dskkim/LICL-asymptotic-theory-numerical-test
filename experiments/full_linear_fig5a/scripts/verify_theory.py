"""Independent MP spectral quadrature + Brent root vs existing closed form."""
import sys,json,csv
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq,minimize_scalar
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from licl.analysis.theory.asymptotic import theory

def independent(tau):
 a=2.;low=(1-np.sqrt(a))**2;high=(1+np.sqrt(a))**2
 def mp(z,power):
  def integrand(t):
   x=(high+low)/2+(high-low)/2*np.cos(t)
   return ((high-low)/2)**2*np.sin(t)**2/(2*np.pi*a*x*(x+z)**power)
  return .5/z**power+quad(integrand,0,np.pi,epsabs=1e-10,epsrel=1e-11)[0]
 def eq(x):return (tau-1)*x+x*x*mp(.01+x,1)-tau*3e-5
 xi=brentq(eq,1e-15,10,xtol=1e-14);z=.01+xi;I=mp(z,1);Ip=-mp(z,2)
 B=1-2*z*I-z*z*Ip;A=.09+z-z*z*I-xi*B
 ce=A/(tau-1+2*xi*I+xi*xi*Ip)
 return dict(xi=xi,icl_E0=.09-1+2*z*I+1.01*B,idg_E0=A,icl_E1=ce*1.01*(I+xi*Ip),idg_E1=ce*(1-2*xi*I-xi*xi*Ip))
def main():
 out=ROOT/'results/tables/full_linear_fig5a';out.mkdir(parents=True,exist_ok=True)
 worst=0
 for t in np.linspace(.2,1.1,41):
  a=theory(t,3e-5,.01,.5,.3);b=independent(t)
  np.testing.assert_allclose(list(a.values()),list(b.values()),rtol=2e-8,atol=2e-10)
  worst=max(worst,max(abs(a[k]-b[k]) for k in a))
 peaks=[]
 for bounds in [(.4,.6),(.9,1.07)]:
  opt=minimize_scalar(lambda t:-independent(t)['idg_E1'],bounds=bounds,method='bounded',options={'xatol':1e-11})
  peaks.append({'tau':float(opt.x),'idg_E1':float(-opt.fun)})
 valley=minimize_scalar(lambda t:independent(t)['idg_E1'],bounds=(.6,.9),method='bounded')
 rows=[dict(tau=float(t),**theory(t,3e-5,.01,.5,.3)) for t in np.linspace(.2,1.1,1801)]
 with (out/'theory.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 report=dict(max_absolute_difference=worst,peaks=peaks,valley={'tau':float(valley.x),'idg_E1':float(valley.fun)},method='MP spectral quadrature with zero atom, Brent root; 41 comparisons; independently optimized maxima')
 (out/'theory_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
