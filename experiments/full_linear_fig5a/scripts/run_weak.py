"""Approved staged main sweep; one worker, atomic resume, fixed absolute deadline."""
import os,sys,time,json,hashlib,traceback,argparse,platform,subprocess
from pathlib import Path
from datetime import datetime,timezone
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import psutil
proc=psutil.Process()
if os.name=='nt':proc.cpu_affinity(proc.cpu_affinity()[-2:]);proc.nice(psutil.NORMAL_PRIORITY_CLASS)
import numpy as np,jax,jax.numpy as jnp,optax
from flax import serialization
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(EXP/'src'),str(ROOT/'src')]
from model import original,squared_norm
from scalar_model import predict,objective
from main_support import atomic,save_json,save_npz,fingerprint,cached_data,stage_jobs,indices

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--summarize-only',action='store_true');ap.add_argument('--arm',choices=['no_decay','l2_1e6'],required=True);ap.add_argument('--phase',type=int,choices=[1,2],default=1);args=ap.parse_args()
 config=EXP/f'configs/weak_{args.arm}.json';c=json.loads(config.read_text());run=ROOT/'runs'/c['run_id'];run.mkdir(parents=True,exist_ok=True)
 if args.summarize_only:
  subprocess.run([sys.executable,'-B',str(EXP/'scripts/summarize_weak.py'),'--arm',args.arm],cwd=ROOT,check=True);return
 lock=(run/'worker.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
 if os.name=='nt':
  import msvcrt
  try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
  except OSError:raise RuntimeError('Another full-linear worker owns the run lock')
 else:
  import fcntl
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 runtime_files=[Path(__file__),EXP/'src/model.py',EXP/'src/scalar_model.py',EXP/'src/main_support.py',EXP/'vendor/transformerold.py',ROOT/'src/softmax_icl/data.py',ROOT/'src/softmax_icl/config.py',config]
 manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in runtime_files}
 env=dict(source_hashes=manifest,jax=jax.__version__,optax=optax.__version__,python=platform.python_version(),devices=[str(d) for d in jax.devices()],affinity=proc.cpu_affinity())
 if (run/'environment.json').exists():assert json.loads((run/'environment.json').read_text())==env,'Runtime/config/environment changed; review before resume'
 else:save_json(run/'environment.json',env)
 if not(run/'deadline.json').exists():
  save_json(run/'deadline.json',json.loads((ROOT/'runs/full_linear_fig5a_main_v1/deadline.json').read_text()))
 deadline=json.loads((run/'deadline.json').read_text());stop=deadline['stop']
 def status(**kw):save_json(run/'status.json',dict(utc=datetime.now(timezone.utc).isoformat(),elapsed_hours=(time.time()-deadline['start'])/3600,**kw))
 def summarize(stage=None):
  subprocess.run([sys.executable,'-B',str(EXP/'scripts/summarize_weak.py'),'--arm',args.arm],cwd=ROOT,check=True)
  if stage:save_json(run/f'stage{stage}_complete.json',dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,models=24,target=128000 if stage==1 else 1100000))
  print('STAGE_COMPLETE',stage,flush=True)
 model=original(c['d']);p0=model.init(jax.random.key(c['init_seed']),jnp.zeros((1,2,c['d']+1)))['params']
 tx=optax.adamw(c['lr'],weight_decay=c['decay']);pool_cache={};eval_cache={}
 @jax.jit
 def metrics(p,G,q,y):
  mse=jnp.mean((predict(p,G,q,c['ell']+1)-y)**2);gr=jax.grad(objective)(p,G,q,y,c['ell']+1,c['lambda_nn'])
  return mse,c['lambda_nn']/2*squared_norm(p),jnp.sqrt(sum(jnp.sum(g*g) for g in jax.tree_util.tree_leaves(gr)))
 def pool(b):
  if b not in pool_cache:pool_cache[b]=np.random.default_rng(c['pool_seed_base']+b).normal(size=(c['k'],c['d']))
  return pool_cache[b]
 def evaldata(b):
  if b not in eval_cache:
   # Keep one pool in RAM; on-disk cache prevents expensive resampling after resume.
   eval_cache.clear();eval_cache[b]={s:cached_data(run/f'eval_pool{b}_{s}.npz',c['evaluation_M'],c[s+'_seed_base']+b,None if s=='icl' else pool(b),c) for s in ['icl','idg']}
  return eval_cache[b]
 if (run/'failure.json').exists():os.replace(run/'failure.json',run/f'failure_previous_{int(time.time())}.json')
 try:
  for stage in [args.phase]:
   if(run/f'stage{stage}_complete.json').exists():continue
   target=128000 if stage==1 else 1100000;jobs=stage_jobs(c,stage)
   for job_index,(n,b,r) in enumerate(jobs):
    jd=run/f'n{n}_pool{b}_data{r}';jd.mkdir(exist_ok=True)
    if (jd/f'pred_{target}.npz').exists():continue
    if time.time()>=stop:status(state='time_limit',stage=stage);summarize();return
    status(state='preparing',stage=stage,n=n,pool=b,dataset=r,target=target,job=job_index,total_jobs=len(jobs))
    ev=evaldata(b);seed=c['dataset_seed_base']+10000*b+100*n+r
    train=cached_data(jd/'data.npz',n,seed,pool(b),c);G,q,y=map(jnp.array,train)
    meta=dict(n=n,pool=b,dataset=r,train_seed=seed,init_seed=c['init_seed'],train_hash=fingerprint(train),eval_hashes={s:fingerprint(a) for s,a in ev.items()},config_hash=manifest[str(config.relative_to(ROOT))])
    if(jd/'metadata.json').exists():assert json.loads((jd/'metadata.json').read_text())==meta
    else:save_json(jd/'metadata.json',meta)
    p=p0;o=tx.init(p);done=0
    if(jd/'latest.msgpack').exists():
     state=serialization.from_bytes(dict(params=p,optimizer=o,step=0),(jd/'latest.msgpack').read_bytes());p,o,done=state['params'],state['optimizer'],int(state['step'])
    def evaluate():
     scalars=list(map(float,metrics(p,G,q,y)))
     arrays=dict(step=done,n=n,pool=b,dataset=r,train_mse=scalars[0],penalty=scalars[1],gradient_norm=scalars[2],train_hash=meta['train_hash'])
     for s,(gg,qq,yy) in ev.items():
      arrays[s]=np.asarray(predict(p,jnp.array(gg),jnp.array(qq),c['ell']+1));arrays[s+'_hash']=meta['eval_hashes'][s]
     assert all(np.all(np.isfinite(a)) for k,a in arrays.items() if not k.endswith('hash'))
     save_npz(jd/f'pred_{done}.npz',**arrays)
     print('CHECKPOINT',stage,n,b,r,done,scalars,flush=True)
    if done in c['checkpoint_steps'] and not(jd/f'pred_{done}.npz').exists():evaluate()
    assert done<=target or (jd/f'pred_{target}.npz').exists(),'Missing historical checkpoint'
    if done>=target:continue
    @jax.jit
    def chunk(p,o,ix):
     def step(carry,i):
      pp,oo=carry;gr=jax.grad(objective)(pp,G[i],q[i],y[i],c['ell']+1,c['lambda_nn']);u,oo=tx.update(gr,oo,pp);return (optax.apply_updates(pp,u),oo),None
     return jax.lax.scan(step,(p,o),ix)[0]
    while done<target:
     if time.time()>=stop:status(state='time_limit',stage=stage,n=n,pool=b,dataset=r,step=done);summarize();return
     ix=jnp.array(indices(c,n,done));t=time.perf_counter();p,o=chunk(p,o,ix);jax.block_until_ready(p);seconds=time.perf_counter()-t;done+=1000
     atomic(jd/'latest.msgpack',serialization.to_bytes(dict(params=p,optimizer=o,step=done)))
     if done in c['checkpoint_steps']:evaluate()
     status(state='running',stage=stage,n=n,pool=b,dataset=r,step=done,target=target,job=job_index,total_jobs=len(jobs),last1000_seconds=seconds)
    del chunk
    jax.clear_caches()
   summarize(stage)
  status(state='complete' if args.phase==2 else 'phase1_complete',models=24)
 except Exception:
  save_json(run/'failure.json',dict(utc=datetime.now(timezone.utc).isoformat(),traceback=traceback.format_exc()));status(state='failed');raise
if __name__=='__main__':main()
