import numpy as np
from scipy.linalg import svd,cho_factor,cho_solve
from licl.models.affine import pred,unpack_full

class Conditional:
 def __init__(self,t,fast=False,scale=3271/np.sqrt(30),lam=1e-6):
  self.scale=scale;self.lam=lam
  self.fast=fast;self.backend='svd';self.t=t;self.c=np.r_[np.arange(960)[t.mask[:960]],([2910] if t.mask[-1] else [])].astype(int);self.free=np.setdiff1d(np.flatnonzero(t.mask),self.c);self.cache=None;self.calls=0
 def evaluate(self,x):
  C=self.scale;LNN=self.lam
  if self.cache is not None and np.array_equal(self.cache[0],x):return self.cache[1:]
  t=self.t;v=np.zeros(2911);v[self.free]=x;Q,K,V,r,b=unpack_full(v);right=np.einsum('nij,j->ni',t.G,V@r);F=(C*t.q[:,:,None]*(right@K)[:,None,:]).reshape(t.n,960)[:,t.mask[:960]]
  if t.mask[-1]:F=np.column_stack((F,np.ones(t.n)))
  if self.fast:
   M=F@F.T;a=t.n*LNN/2;cf=cho_factor(M+a*np.eye(t.n));alpha=cho_solve(cf,t.y)
   for _ in range(3):alpha+=cho_solve(cf,t.y-M@alpha-a*alpha)
   v[self.c]=F.T@alpha;f,J=pred(v,t.G,t.q,True,self.scale);res=f-t.y;gg=2*J.T@res/t.n+LNN*v;den=max(LNN*np.linalg.norm(v),1e-12)
   if np.linalg.norm(gg[self.c])/den<5e-4 and np.linalg.norm(gg[self.free])/den>.05:
    obj=float(np.mean(res**2)+LNN/2*(v@v));self.backend='refined_dual';self.calls+=1;self.cache=(x.copy(),obj,gg[self.free],v,gg);return self.cache[1:]
  self.backend='svd'
  u,s,vt=svd(F,full_matrices=False,check_finite=False);v[self.c]=vt.T@((s/(s*s+t.n*LNN/2))*(u.T@t.y));f,J=pred(v,t.G,t.q,True,self.scale);res=f-t.y;g=2*J.T@res/t.n+LNN*v;obj=float(np.mean(res**2)+LNN/2*(v@v));self.basis=(u,s,vt);self.calls+=1;self.cache=(x.copy(),obj,g[self.free],v,g)
  return self.cache[1:]
 def fun(self,x):
  obj,g,_,_=self.evaluate(x);return obj/self.lam,g/self.lam
