import numpy as np
from licl.models.affine import pred
from .affine_hessian import hessian

def reduced_hessian(c,x):
 LNN=c.lam
 val,g,v,gg=c.evaluate(x);t=c.t;f,J=pred(v,t.G,t.q,True,c.scale);_,_,_,RR=hessian(v,t.G,t.q,t.y,return_residual=True,scale=c.scale,lam=c.lam);u,s,vt=c.basis;JF=J[:,c.free];Z=u.T@JF;orth=JF-u@Z;a=2*s*s/t.n+LNN;RC=RR[np.ix_(c.c,c.free)];VR=vt@RC
 Xr=(RC-vt.T@VR)/LNN+vt.T@(VR/a[:,None]);Xd=vt.T@((2*s/t.n/a)[:,None]*Z)
 W=Z*np.sqrt(LNN/a)[:,None]
 H=2/t.n*(W.T@W+orth.T@orth)+LNN*np.eye(len(x))+RR[np.ix_(c.free,c.free)]-Xd.T@RC-RC.T@Xd-RC.T@Xr
 return (H+H.T)/2
