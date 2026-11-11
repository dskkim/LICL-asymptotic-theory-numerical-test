"""Independent conditional stationarity checks on small synthetic contexts."""
from als_architecture import *
def main():
 rng=np.random.default_rng(765);n=8;Z=rng.normal(size=(n,7,32));Z[:,:,-1]=1;G=np.einsum('nti,ntj->nij',Z,Z)/7;q=rng.normal(size=(n,32));q[:,30]=0;q[:,-1]=1;y=rng.normal(size=n);reg=n*LNN/2;rows=[]
 for variant in ['full','both']:
  v,_=init_full();mask=mask_for(variant);v*=mask
  def loss(v):return np.mean((pred(v,G,q)-y)**2)+LNN/2*(v@v)
  for label,begin,end in [('Q',0,960),('K',960,1920),('V',1920,2880),('readout',2880,2911)]:
   before=loss(v)
   if label=='V':
    Q,K,V,r,b=unpack_full(v);A=C*np.einsum('nij,nj->ni',G,q@Q@K.T);active=np.any(mask[1920:2880].reshape(32,30),axis=1);r2=r@r;VV=np.zeros((32,30));VV[active]=linear_block(A[:,active],y-b,reg/r2)[:,None]*r[None,:]/r2;v[1920:2880]=VV.ravel()
   else:
    f,J=pred(v,G,q,True);indices=np.arange(begin,end)[mask[begin:end]];target=y if label=='readout' else y-v[-1];v[indices]=linear_block(J[:,indices],target,reg)
   f,J=pred(v,G,q,True);indices=np.arange(begin,end)[mask[begin:end]];g=2*J[:,indices].T@(f-y)/n+LNN*v[indices];err=float(np.max(np.abs(g)));after=loss(v)
   assert err<1e-8,(variant,label,err)
   assert after<=before+1e-12*max(before,1),(variant,label,before,after)
   rows.append(dict(variant=variant,block=label,gradient_inf=err,objective_before=before,objective_after=after))
 save_json(RUN/'ALS_validation.json',dict(passed=True,checks=rows));print(rows)
if __name__=='__main__':main()
