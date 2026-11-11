"""Linear lifted feature control; strict superset, NOT the factorized model."""
from stationary_newton import *
def features(G,q):
 i,j=np.triu_indices(32);s=G[:,i,j]*np.where(i==j,1,np.sqrt(2));qa=q[:,np.r_[np.arange(30),31]]
 return np.column_stack(((qa[:,:,None]*s[:,None,:]).reshape(len(q),-1),np.ones(len(q))))
def coefficients(v):
 Q,K,V,r,b=unpack_full(v);T=Q@K.T;w=V@r;i,j=np.triu_indices(32);aa=np.r_[np.arange(30),31];B=[]
 for a in aa:B.append(C*np.where(i==j,T[a,i]*w[j],(T[a,i]*w[j]+T[a,j]*w[i])/np.sqrt(2)))
 return np.r_[np.array(B).ravel(),b]
def validate():
 t=FullTask(630,0,0,'full');v,_=init_full();F=features(t.G[:10],t.q[:10]);predicted=F@coefficients(v);actual=pred(v,t.G[:10],t.q[:10]);err=float(np.max(np.abs(predicted-actual)));assert err<1e-9
 save_json(NEW/'lifted_control_validation.json',dict(passed=True,feature_columns=F.shape[1],forward_max_error=err,function_space='strict superset: unrestricted symmetric coefficient matrices vs rank<=2 matrices sharing a value vector',training_executed=False))
if __name__=='__main__':validate()
