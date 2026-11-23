import numpy as np
from licl.models.affine import pred,unpack_full

def hessian(v,G,q,y,return_residual=False,scale=3271/np.sqrt(30),lam=1e-6):
 C=scale;LNN=lam
 f,J=pred(v,G,q,True,scale);n=len(y);g=2*J.T@(f-y)/n+LNN*v;H=2*(J.T@J)/n+LNN*np.eye(len(v));Q,K,V,r,b=unpack_full(v);w=V@r;W=(2*C/n)*np.einsum('n,na,nbc->abc',f-y,q,G)
 R=np.zeros_like(H)
 blocks=[(0,960,np.kron(np.einsum('abc,c->ab',W,w),np.eye(30))),
 (0,1920,np.einsum('abc,bh,g->ahcg',W,K,r).reshape(960,960)),
 (0,2880,np.einsum('abc,bh,cg->ahg',W,K,V).reshape(960,30)),
 (960,1920,np.einsum('abc,ah,g->bhcg',W,Q,r).reshape(960,960)),
 (960,2880,np.einsum('abc,ah,cg->bhg',W,Q,V).reshape(960,30)),
 (1920,2880,(np.einsum('abc,ab->c',W,Q@K.T)[:,None,None]*np.eye(30)).reshape(960,30))]
 for a,b,B in blocks:R[a:a+B.shape[0],b:b+B.shape[1]]+=B;R[b:b+B.shape[1],a:a+B.shape[0]]+=B.T
 return (f,g,H+R,R) if return_residual else (f,g,H+R)
