"""Evaluate an interrupted A checkpoint only; no training/update."""
from common import *
def main():
 for jd in RUN.glob('A_d*'):
  if not (jd/'latest.msgpack').exists():continue
  state=serialization.msgpack_restore((jd/'latest.msgpack').read_bytes());step=int(state['step']);hist=json.loads((jd/'metrics.json').read_text())
  if any(r['step']==step for r in hist):continue
  d=int(jd.name.split('_')[1][1:]);n=int(jd.name.split('_')[2][1:]);rep=int(jd.name.split('_')[3][1:]);p=state['params']
  with np.load(jd/'data.npz') as z:G,q,y=[z[k] for k in ['G','q','y']];dh=str(z['hash'])
  with np.load(RUN/f'A_eval_d{d}.npz') as z:ev=[z[k] for k in ['G','q','y']]
  pred=jax.jit(lambda p,G,q:predict(p,G,q,d+1));tr=np.asarray(pred(p,G,q));ph=np.concatenate([np.asarray(pred(p,ev[0][i:i+256],ev[1][i:i+256])) for i in range(0,len(ev[2]),256)])
  old=np.load(jd/f'pred_{hist[-1]["step"]}.npz')['pred'];row=dict(d=d,n=n,tau=n/d/d,rep=rep,step=step,train_mse=float(np.mean((tr-y)**2)),icl_mse=float(np.mean((ph-ev[2])**2)),prediction_rms_change=float(np.sqrt(np.mean((ph-old)**2))),seconds=float(state['elapsed']),train_hash=dh,gradient_norm=float(optax.global_norm(jax.grad(objective)(p,jnp.array(G),jnp.array(q),jnp.array(y),d+1,0.))))
  save_npz(jd/f'pred_{step}.npz',pred=ph,train_pred=tr,targets=ev[2]);hist.append(row);save_json(jd/'metrics.json',hist);print(row)
if __name__=='__main__':main()