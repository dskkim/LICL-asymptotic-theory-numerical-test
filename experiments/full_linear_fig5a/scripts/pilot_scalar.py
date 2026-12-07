"""Bounded pilot ONLY. No main-sweep entry point. CPU affinity avoids main worker changes."""
import os,sys,time,json,csv,hashlib,platform,argparse
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import psutil
proc=psutil.Process()
if os.name=='nt':
 proc.cpu_affinity(proc.cpu_affinity()[-2:]);proc.nice(psutil.NORMAL_PRIORITY_CLASS)
import numpy as np
import jax,jax.numpy as jnp,optax
from flax import serialization
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(EXP/'src'),str(ROOT/'src')]
from model import original,compress,decomposition
from scalar_model import predict,objective
from licl.training.data.contexts import sample_contexts

def atomic(path,b):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_bytes(b)
 for attempt in range(40):
  try:os.replace(tmp,path);return
  except PermissionError:
   if attempt==39:raise
   time.sleep(.05)
def js(path,v):atomic(path,json.dumps(v,indent=2).encode())
def make_data(n,seed,pool):
 # Independently seeded chunks of actual Gaussian tokens, not an asymptotic sampler.
 arrays=[[],[],[]]
 for j,start in enumerate(range(0,n,16)):
  data=sample_contexts(n=min(16,n-start),ell=3270,d=30,sigma=.3,seed=int(np.random.SeedSequence([seed,j]).generate_state(1)[0]),pool=pool,distribution='icl' if pool is None else 'train')
  G,q=compress(data.tokens)
  for a,v in zip(arrays,[G,q,data.targets]):a.append(v)
 return tuple(np.concatenate(a) for a in arrays)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=128000);ap.add_argument('--max-seconds',type=int,default=600);ap.add_argument('--require-gpu',action='store_true');args=ap.parse_args()
 if not 1000<=args.steps<=128000 or args.steps%1000 or not 1<=args.max_seconds<=600:raise ValueError('This entry point permits only <=128000-step, <=600-second pilots')
 devices=jax.devices()
 if args.require_gpu and not any(d.platform=='gpu' for d in devices):raise RuntimeError('No usable JAX GPU. No pilot started.')
 out=ROOT/'runs/full_linear_fig5a_benchmark_v2';out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():print('Already complete; use recorded results.');return
 used_elapsed=json.loads((out/'status.json').read_text()).get('elapsed_seconds',0) if (out/'status.json').exists() else 0
 start=time.perf_counter();stop=start+max(0,args.max_seconds-used_elapsed)
 env=dict(devices=[str(d) for d in devices],jax=jax.__version__,optax=optax.__version__,python=platform.python_version(),affinity=proc.cpu_affinity(),ram_bytes=psutil.virtual_memory().total,gpu_memory=None,gpu_memory_note='No GPU measurements on CPU backend',steps=args.steps,seconds_cap=args.max_seconds,source_hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in EXP.rglob('*.py')})
 if (out/'environment.json').exists():
  old=json.loads((out/'environment.json').read_text());assert old['source_hashes']==env['source_hashes'],'Source changed; use a reviewed new run ID'
 js(out/'environment.json',env)
 pool=np.random.default_rng(2101).normal(size=(15,30));t=time.perf_counter()
 validation={s:make_data(512,seed,None if s=='icl' else pool) for s,seed in [('icl',2201),('idg',2301)]}
 js(out/'data_record.json',dict(pool_seed=2101,init_seed=301,minibatch_seed=401,validation_seeds={'icl':2201,'idg':2301},validation_M=512,validation_hashes={s:hashlib.sha256(b''.join(a.tobytes() for a in arr)).hexdigest() for s,arr in validation.items()},validation_generation_seconds=time.perf_counter()-t))
 m=original(30);p0=m.init(jax.random.key(301),jnp.zeros((1,2,31)))['params']
 env['parameter_count']=sum(a.size for a in jax.tree_util.tree_leaves(p0));js(out/'environment.json',env)
 # 6 original baseline models, then 10 explicit-L2 controls at tau=.7 only.
 jobs=[(n,r,'upstream',0.,1e-4) for n in [450,630,900] for r in range(2)]
 jobs += [(630,r,'l2_'+str(lam),lam,0.) for lam in [0.,1e-7,1e-6,1e-5,1e-4] for r in range(2)]
 @jax.jit
 def metrics(p,G,q,y,lam):
  mse=jnp.mean((predict(p,G,q,3271)-y)**2)
  grad=jax.grad(objective)(p,G,q,y,3271,lam)
  return mse,objective(p,G,q,y,3271,lam)-mse,jnp.sqrt(sum(jnp.sum(g*g) for g in jax.tree_util.tree_leaves(grad)))
 cache={};runtimes=[]
 for n,r,arm,lam,decay in jobs:
  target=args.steps if arm=='upstream' else 8000
  jd=out/f'n{n}_data{r}_{arm}';jd.mkdir(exist_ok=True)
  if (jd/'complete.json').exists():continue
  if time.perf_counter()>stop:break
  t=time.perf_counter()
  if (n,r) not in cache:cache[n,r]=make_data(n,310000+10*n+r,pool)
  generation=time.perf_counter()-t
  G,q,y=map(jnp.array,cache[n,r]);batch=n//10
  tx=optax.adamw(1e-4,weight_decay=decay);p=p0;o=tx.init(p);done=0
  if (jd/'latest.msgpack').exists():
   state=serialization.from_bytes({'params':p,'optimizer':o,'step':0},(jd/'latest.msgpack').read_bytes());p,o,done=state['params'],state['optimizer'],int(state['step'])
  def chunk(p,o,indices):
   def step(carry,ix):
    pp,oo=carry;grad=jax.grad(objective)(pp,G[ix],q[ix],y[ix],3271,lam);updates,oo=tx.update(grad,oo,pp)
    return (optax.apply_updates(pp,updates),oo),None
   return jax.lax.scan(step,(p,o),indices)[0]
  compiled=jax.jit(chunk);records=[]
  if (jd/'metrics.json').exists():records=json.loads((jd/'metrics.json').read_text())
  def evaluate(step,p,seconds,compile_s):
   tr,pen,gn=map(float,metrics(p,G,q,y,lam))
   row=dict(step=step,train_mse=tr,penalty=pen,objective_gradient_norm=gn,seconds=seconds,compile_seconds=compile_s)
   for s,(g0,q0,y0) in validation.items():
    pred=np.asarray(predict(p,jnp.array(g0),jnp.array(q0),3271));row[s+'_validation_mse']=float(np.mean((pred-y0)**2))
   records.append(row);js(jd/'metrics.json',records);print(n,r,arm,row,flush=True)
  if done==0:evaluate(0,p,0,0)
  first=True
  while done<target and time.perf_counter()<stop:
   rng=np.random.default_rng(np.random.SeedSequence([401,n,done]));ix=np.array([rng.choice(n,batch,replace=False) for _ in range(1000)],dtype=np.int32)
   t=time.perf_counter();indices=jnp.array(ix)
   if first:
    executable=compiled.lower(p,o,indices).compile();compile_s=time.perf_counter()-t;first=False
   else:compile_s=0
   t=time.perf_counter();p,o=executable(p,o,indices);jax.block_until_ready(p);elapsed=time.perf_counter()-t
   done+=1000
   atomic(jd/'latest.msgpack',serialization.to_bytes(dict(params=p,optimizer=o,step=done)))
   if done%8000==0 or done==target:evaluate(done,p,elapsed,compile_s)
   js(out/'status.json',dict(state='pilot_running',target=target,n=n,dataset=r,arm=arm,step=done,elapsed_seconds=used_elapsed+time.perf_counter()-start))
  if done==target:
   preds={s:np.asarray(predict(p,jnp.array(g),jnp.array(qq),3271)) for s,(g,qq,_) in validation.items()}
   np.savez(jd/'predictions.npz',**preds)
   js(jd/'complete.json',dict(n=n,tau=n/900,dataset=r,arm=arm,lambda_nn=lam,decay=decay,lr=1e-4,batch=batch,updates=done,train_seed=310000+10*n+r,initialization_seed=301,data_generation_seconds=generation,training_data_hash=hashlib.sha256(b''.join(a.tobytes() for a in cache[n,r])).hexdigest()))
  runtimes.extend([x['seconds']/1000 for x in records if x['seconds']>0])
 completed=len(list(out.glob('*/complete.json')))
 result=dict(state='complete' if completed==len(jobs) else 'pilot_time_limit',completed_models=completed,total_models=len(jobs),elapsed_seconds=used_elapsed+time.perf_counter()-start,rss_bytes=proc.memory_info().rss,peak_working_set_bytes=getattr(proc.memory_info(),'peak_wset',None),sampled_chunk_seconds_per_update_median=float(np.median(runtimes)) if runtimes else None,sampled_chunk_seconds_per_update_max=float(max(runtimes)) if runtimes else None)
 js(out/'status.json',result)
 if completed==len(jobs):js(out/'complete.json',result)
 # Exact finite-ensemble sanity check on calibration only; not a peak selection rule.
 decomp=[]
 for n in [450,630,900]:
  for arm in ['upstream']+(['l2_'+str(l) for l in [0.,1e-7,1e-6,1e-5,1e-4]] if n==630 else []):
   files=[out/f'n{n}_data{r}_{arm}/predictions.npz' for r in range(2)]
   if all(f.exists() for f in files):
    for s in validation:decomp.append(dict(n=n,tau=n/900,arm=arm,split=s,**decomposition(np.stack([np.load(f)[s] for f in files]),validation[s][2])))
 js(out/'decomposition.json',decomp);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
