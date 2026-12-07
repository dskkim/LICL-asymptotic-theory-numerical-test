"""Vectorized tau evaluation of the existing closed-form reference; no training."""
import numpy as np
from .asymptotic import theory

def curve_array(taus,lam,gamma=.01,kappa=.5,sigma=.3):
    tau=np.asarray(taus,dtype=float)
    if np.any(tau<=0) or lam<=0 or gamma<=0 or kappa<=0:raise ValueError('Positive tau, lambda, gamma, kappa required')
    a=1/kappa
    def mp(z):
        b=z+1-a;disc=np.sqrt(b*b+4*a*z)
        # Use masked evaluation to avoid cancellation and irrelevant branch warnings.
        out=np.empty_like(z);mask=b<0
        out[mask]=(disc[mask]-b[mask])/(2*a*z[mask]);out[~mask]=2/(disc[~mask]+b[~mask])
        return out,-(a*out*out+out)/disc
    lo=np.full_like(tau,1e-20);hi=np.full_like(tau,max(1.,lam))
    def f(x):return tau-1+x*mp(gamma+x)[0]-tau*lam/x
    while np.any(f(hi)<0):hi=np.where(f(hi)<0,hi*2,hi)
    for _ in range(160):
        mid=(lo+hi)/2;above=f(mid)>0;hi=np.where(above,mid,hi);lo=np.where(above,lo,mid)
    xi=(lo+hi)/2;z=gamma+xi;v,dv=mp(z);B=1-2*z*v-z*z*dv
    A=sigma*sigma+z-z*z*v-xi*B;ce=A/(tau-1+2*xi*v+xi*xi*dv)
    return dict(xi=xi,icl_E0=sigma*sigma-1+2*z*v+(1+gamma)*B,idg_E0=A,icl_E1=ce*(1+gamma)*(v+xi*dv),idg_E1=ce*(1-2*xi*v-xi*xi*dv))
