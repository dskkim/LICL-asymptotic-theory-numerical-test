from stationary_newton import *
def components(v,G,q):
 Q,K,V,r,b=unpack_full(v);T=Q@K.T;w=V@r;x=q[:,:30];u=T[:30,:30];z=T[:30,30];wx=w[:30];wy=w[30]
 A=wy*u+z[:,None]*wx[None,:];H=C*(np.einsum('ni,ij,nj->n',x,A,G[:,:30,30])+wy*(x@z)*G[:,30,30]);self_term=C/(ELL+1)*np.einsum('ni,ij,nj->n',x,u,x)*(x@wx);xx=C*np.einsum('ni,ij,njk,k->n',x,u,G[:,:30,:30],wx)-self_term;f=pred(v,G,q)
 return np.stack([H,xx,self_term,f-H-xx-self_term])
def validate():
 t=FullTask(630,0,0,'full');v,_=init_full();checks=[]
 for variant in ['full','both','no_bias','value_x_zero']:
  vv=v*mask_for(variant);a=components(vv,t.G[:8],t.q[:8]);err=float(np.max(np.abs(a.sum(axis=0)-pred(vv,t.G[:8],t.q[:8]))));assert err<1e-10
  if variant=='both':assert np.max(np.abs(a[1:]))<1e-10
  if variant=='no_bias':assert np.max(np.abs(a[-1]))<1e-10
  if variant=='value_x_zero':assert np.max(np.abs(a[1:3]))<1e-10
  checks.append(dict(variant=variant,sum_error=err))
 save_json(NEW/'components_validation.json',dict(passed=True,checks=checks,labels=['H','context_xx','query_self','affine_remainder'],interpretation='algebraic decomposition; no frozen ablation is treated as retraining'))
if __name__=='__main__':validate()
