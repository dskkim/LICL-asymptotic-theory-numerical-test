"""Output-preserving gauge diagnostics only; never overwrites trained factors."""
from core import *
def inspect(jd,t):
 z=load(jd/'latest.npz');v=z['parameters'];q,k,vy,r=unpack(v);u,s,vt=np.linalg.svd(q@k.T,full_matrices=False);balanced=v.copy();balanced[:900]=(u*np.sqrt(s)).ravel();balanced[900:1830]=(vt.T*np.sqrt(s)).ravel();before=rla_weights(v);after=rla_weights(balanced);rel=float(np.linalg.norm(after-before)/max(np.linalg.norm(before),1e-300));assert rel<1e-10
 record=dict(source=str(jd.relative_to(ROOT)),output_preserving_relative_RLA_change=rel,before=t.metrics(v,0,0.),balanced=t.metrics(balanced,0,0.),before_Q_condition=float(np.linalg.cond(q)),before_K_condition=float(np.linalg.cond(k)),after_Q_condition=float(np.linalg.cond(unpack(balanced)[0])),after_K_condition=float(np.linalg.cond(unpack(balanced)[1])),used_for_training=False)
 return record
if __name__=='__main__':
 records=[inspect(RUN/'A_gn_seed301',Task())]
 p=RUN/'B/n450_pool0_data3'
 if (p/'latest.npz').exists():records.append(inspect(p,Task(450,0,3)))
 save_json(RUN/'gauge_diagnostics.json',records)