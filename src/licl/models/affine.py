"""Validated d=30 affine KQV layout; explicit attention scale."""
import numpy as np

def unpack_full(v):return v[:960].reshape(32,30),v[960:1920].reshape(32,30),v[1920:2880].reshape(32,30),v[2880:2910],v[2910]

def mask_for(name):
 mask=np.ones(2911,dtype=bool)
 if name in ['no_bias','both']:
  for start in [0,960,1920]:mask[start+930:start+960]=False
  mask[-1]=False
 if name in ['value_x_zero','both']:mask[1920:2820]=False
 return mask

def pred(v,G,q,jac=False,scale=3271/np.sqrt(30)):
 C=scale
 if G.shape[1:]!=(32,32) or q.shape[1]!=32 or len(v)!=2911:raise ValueError("Affine layout currently requires d=30, 2911 factors")
 Q,K,V,r,b=unpack_full(v);left=q@Q;right=np.einsum('nij,j->ni',G,V@r);out=C*np.sum((left@K.T)*right,axis=1)+b
 if not jac:return out
 adj=np.einsum('nij,nj->ni',G,left@K.T)
 J=np.concatenate([(C*q[:,:,None]*(right@K)[:,None,:]).reshape(len(q),-1),(C*right[:,:,None]*left[:,None,:]).reshape(len(q),-1),(C*adj[:,:,None]*r[None,None,:]).reshape(len(q),-1),C*adj@V,np.ones((len(q),1))],axis=1)
 return out,J
