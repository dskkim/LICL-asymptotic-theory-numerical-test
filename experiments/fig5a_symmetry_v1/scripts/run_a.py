"""Bounded Fig5A replication. No constraints, original factors/AdamW/loss."""
from common import *
TSTART=time.time();DEADLINE=min(TSTART+6600,json.loads((RUN/'budget.json').read_text())['hard_deadline_epoch']-120)
if (RUN/'A_config.json').exists():DEADLINE=min(DEADLINE,json.loads((RUN/'A_config.json').read_text())['deadline_epoch'])
TAUS=[.7,1.,1.3];SEEDS=[0,1];CPS=[32000,64000,128000,256000]

def main():
 bench=json.loads((RUN/'benchmark.json').read_text());rates={r['d']:r['updates_per_second'] for r in bench}
 estimate=(6*256000/rates[40]+3*128000/rates[80])*1.2
 target=256000
 cfg=dict(d=[40,80],tau=TAUS,repetitions={'40':2,'80':1},alpha=1,sigma=.1,kappa='infinity',optimizer='AdamW',learning_rate=1e-4,weight_decay=1e-4,explicit_L2=0,loss='mean squared error',batch='floor(n/10) without replacement',target_updates={'40':256000,'80':128000},test_contexts=4096,A_wall_seconds_limit=6600,estimated_training_seconds=estimate,deadline_epoch=DEADLINE,init_seed='301+rep',dataset_seed='810000+d*10+rep; each tau independently seeded with n',evaluation_seed='910000+d',precision='float32')
 save_json(RUN/'A_config.json',cfg);print('PLAN',cfg,flush=True)
 rows=[]
 # Cover each dimension before any optional extension. No decisions based on test error.
 for stage in [128000,256000]:
  for d in ([40,80] if stage==128000 else [40]):
   evpath=RUN/f'A_eval_d{d}.npz'
   if not evpath.exists():
    a=data(4096,d,910000+d);save_npz(evpath,G=a[0],q=a[1],y=a[2],hash=fingerprint(a))
   with np.load(evpath) as z:ev=tuple(z[k] for k in ['G','q','y'])
   evalpred=jax.jit(lambda p,G,q:predict(p,G,q,d+1))
   for tau in TAUS:
    n=round(tau*d*d);tx,chunk=make(d,n)
    for rep in (SEEDS if d==40 else [0]):
     jd=RUN/f'A_d{d}_n{n}_r{rep}';jd.mkdir(exist_ok=True)
     if time.time()>DEADLINE-20:save_json(RUN/'A_status.json',dict(state='time_limit',stage=stage));return
     dp=jd/'data.npz'
     if not dp.exists():
      a=data(n,d,int(np.random.SeedSequence([810000,d,rep,n]).generate_state(1)[0]));save_npz(dp,G=a[0],q=a[1],y=a[2],hash=fingerprint(a))
     with np.load(dp) as z:a=tuple(z[k] for k in ['G','q','y']);dh=str(z['hash'])
     G,q,y=map(jnp.array,a);p=original(d).init(jax.random.key(301+rep),jnp.zeros((1,2,d+1)))['params'];o=tx.init(p);state=dict(params=p,optimizer=o,step=0,elapsed=0.)
     if (jd/'latest.msgpack').exists():state=serialization.from_bytes(state,(jd/'latest.msgpack').read_bytes())
     p,o,step,elapsed=state['params'],state['optimizer'],int(state['step']),float(state['elapsed']);history=json.loads((jd/'metrics.json').read_text()) if (jd/'metrics.json').exists() else [];begin=time.monotonic()
     while step<stage and time.time()<DEADLINE-10:
      rng=np.random.default_rng(np.random.SeedSequence([501,d,n,rep,step]));ix=np.array([rng.choice(n,n//10,False) for _ in range(500)],dtype='int32')
      (p,o),ls=chunk(p,o,G,q,y,ix);jax.block_until_ready(p);step+=500
      if step%8000==0:
       atomic(jd/'latest.msgpack',serialization.to_bytes(dict(params=p,optimizer=o,step=step,elapsed=elapsed+time.monotonic()-begin)));save_json(RUN/'A_status.json',dict(state='running',d=d,tau=tau,rep=rep,step=step,stage=stage))
      if step in CPS:
       yh=np.asarray(evalpred(p,G,q));ph=np.concatenate([np.asarray(evalpred(p,ev[0][i:i+256],ev[1][i:i+256])) for i in range(0,4096,256)])
       lastpath=jd/f'pred_{history[-1]["step"]}.npz' if history else None
       drift=float(np.sqrt(np.mean((ph-np.load(lastpath)['pred'])**2))) if lastpath and lastpath.exists() else None
       rec=dict(d=d,n=n,tau=n/d/d,rep=rep,step=step,train_mse=float(np.mean((yh-a[2])**2)),icl_mse=float(np.mean((ph-ev[2])**2)),prediction_rms_change=drift,seconds=elapsed+time.monotonic()-begin,train_hash=dh,gradient_norm=float(optax.global_norm(jax.grad(objective)(p,G,q,y,d+1,0.))))
       save_npz(jd/f'pred_{step}.npz',pred=ph,train_pred=yh,targets=ev[2]);history.append(rec);save_json(jd/'metrics.json',history);print(rec,flush=True)
     atomic(jd/'latest.msgpack',serialization.to_bytes(dict(params=p,optimizer=o,step=step,elapsed=elapsed+time.monotonic()-begin)))
    jax.clear_caches()
  if time.time()>=DEADLINE-10:
   save_json(RUN/'A_status.json',dict(state='time_limit',stage=stage));return
  save_json(RUN/f'A_stage_{stage}_complete.json',dict(step=stage,elapsed=time.time()-TSTART))
 save_json(RUN/'A_status.json',dict(state='complete',step=target,total_seconds=time.time()-TSTART))
if __name__=='__main__':
 try:main()
 except BaseException:
  import traceback;save_json(RUN/'A_failure.json',dict(traceback=traceback.format_exc()));raise