import numpy as np

def predict(Q,K,v,G,q,c):return c*np.sum((q@Q@K.T)*np.einsum('nij,j->ni',G,v),axis=1)

def full_grad(Q,K,v,G,q,y,c,lam):
 r=predict(Q,K,v,G,q,c)-y;n=len(y);left=q@Q;right=G@v
 gq=2*c/n*q.T@(r[:,None]*(right@K))+lam*Q
 gk=2*c/n*right.T@(r[:,None]*left)+lam*K
 F=c*np.einsum('nij,nj->ni',G,left@K.T)
 gv=2/n*F.T@r+lam*v
 obj=float(np.mean(r*r)+lam/2*(np.sum(Q*Q)+np.sum(K*K)+v@v))
 return obj,np.r_[gq.ravel(),gk.ravel(),gv]
