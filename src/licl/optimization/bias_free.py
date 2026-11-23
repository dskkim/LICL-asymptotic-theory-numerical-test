import numpy as np
from scipy.linalg import cho_factor,cho_solve
from licl.models.bias_free import predict,full_grad

class ConditionalValue:
 def __init__(self,G,q,y,c,lam):self.G=G;self.q=q;self.y=y;self.c=c;self.lam=lam;self.m=q.shape[1];self.cache=None
 def evaluate(self,x):
  if self.cache is not None and np.array_equal(x,self.cache[0]):return self.cache[1:]
  m=self.m;Q=x[:m*m].reshape(m,m);K=x[m*m:].reshape(m,m)
  F=self.c*np.einsum('nij,nj->ni',self.G,self.q@Q@K.T)
  v=cho_solve(cho_factor(F.T@F+len(self.y)*self.lam/2*np.eye(m)),F.T@self.y)
  obj,g=full_grad(Q,K,v,self.G,self.q,self.y,self.c,self.lam)
  self.cache=(x.copy(),obj,g[:2*m*m],Q,K,v,g)
  return self.cache[1:]
 def fun(self,x):a=self.evaluate(x);return a[0]/self.lam,a[1]/self.lam
class Curvature(ConditionalValue):
 def hp(self,x,dx):
  obj,g,Q,K,v,fullg=self.evaluate(x);m=self.m;n=len(self.y);c=self.c
  dQ=dx[:m*m].reshape(m,m);dK=dx[m*m:].reshape(m,m)
  left=self.q@Q;dl=self.q@dQ
  F=c*np.einsum('nij,nj->ni',self.G,left@K.T)
  dF=c*np.einsum('nij,nj->ni',self.G,dl@K.T+left@dK.T)
  res=F@v-self.y
  dv=cho_solve(cho_factor(F.T@F+n*self.lam/2*np.eye(m)),-dF.T@res-F.T@(dF@v))
  dr=dF@v+F@dv;right=self.G@v;dright=self.G@dv
  hq=2*c/n*self.q.T@(dr[:,None]*(right@K)+res[:,None]*(dright@K+right@dK))+self.lam*dQ
  hk=2*c/n*(dright.T@(res[:,None]*left)+right.T@(dr[:,None]*left+res[:,None]*dl))+self.lam*dK
  return np.r_[hq.ravel(),hk.ravel()]/self.lam
