"""Further exact reassociation through scalar readout; all original leaves trained."""
import jax.numpy as jnp
from model import squared_norm

def predict(p,G,q,length):
 a=p['LinearSelfAttentionBlock_0']
 def affine(n):return jnp.concatenate([a[n]['kernel'],a[n]['bias'][None]],axis=0)
 Q,K,V=[affine(n) for n in ['query','key','value']]
 # These composites are recomputed from trainable original factors each update.
 # They are NOT independently optimized effective-regression parameters.
 left=q@(Q@K.T)
 right=jnp.einsum('bij,j->bi',G,(V@p['Dense_0']['kernel']).ravel())
 return jnp.sum(left*right,axis=-1)*(length/jnp.sqrt(Q.shape[1]))+p['Dense_0']['bias'][0]

def objective(p,G,q,y,length,lam=0.):
 return jnp.mean((predict(p,G,q,length)-y)**2)+lam/2*squared_norm(p)
