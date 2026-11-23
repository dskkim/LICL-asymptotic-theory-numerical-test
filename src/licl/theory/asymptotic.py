import numpy as np

def theory(tau,lam,gamma=.001,kappa=.5,sigma=.1):
    def mp(z):
        a=1/kappa;b=z+1-a;disc=np.sqrt(b*b+4*a*z)
        v=(disc-b)/(2*a*z) if b<0 else 2/(disc+b)
        return v,-(a*v*v+v)/disc
    lo=1e-20;hi=max(1.,lam)
    def f(x):return tau-1+x*mp(gamma+x)[0]-tau*lam/x
    while f(hi)<0:hi*=2
    for _ in range(160):
        mid=(lo+hi)/2
        if f(mid)>0:hi=mid
        else:lo=mid
    xi=(lo+hi)/2;z=gamma+xi;v,dv=mp(z)
    B=1-2*z*v-z*z*dv
    A=sigma*sigma+z-z*z*v-xi*B
    ce=A/(tau-1+2*xi*v+xi*xi*dv)
    return dict(xi=xi,icl_E0=sigma*sigma-1+2*z*v+(1+gamma)*B,
        idg_E0=A,icl_E1=ce*(1+gamma)*(v+xi*dv),idg_E1=ce*(1-2*xi*v-xi*xi*dv))
