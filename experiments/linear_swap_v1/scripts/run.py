"""Independent compact-statistics Transformer linear-attention screening.
CPU affinity and below-normal priority are set BEFORE importing JAX.
"""
import os,ctypes
os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
RESOURCE={}
if os.name=='nt':
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    handle=kernel.GetCurrentProcess();pm=ctypes.c_size_t();sm=ctypes.c_size_t()
    kernel.GetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    kernel.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
    if not kernel.GetProcessAffinityMask(handle,ctypes.byref(pm),ctypes.byref(sm)):raise ctypes.WinError(ctypes.get_last_error())
    available=[i for i in range(64) if pm.value&(1<<i)];chosen=available[-2:]
    mask=sum(1<<i for i in chosen)
    if not kernel.SetProcessAffinityMask(handle,mask):raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.SetPriorityClass(handle,0x4000):raise ctypes.WinError(ctypes.get_last_error())
    RESOURCE=dict(logical_cpus=chosen,priority='BELOW_NORMAL')
import sys,time,json,csv,argparse,hashlib,traceback
from pathlib import Path
EXPERIMENT=Path(__file__).resolve().parents[1];ROOT=EXPERIMENT.parents[1]
sys.path[:0]=[str(ROOT/'src'),str(EXPERIMENT/'src')]
import numpy as np
import jax,jax.numpy as jnp,optax
from flax import serialization
from softmax_icl.model import make_model
from softmax_icl.data import make_task_pool,array_hash
from softmax_icl.provenance import environment_record
from gram_data import sample,reduced_features
from swap_model import apply,objective,norm2
from datetime import datetime,timezone

RUN=ROOT/'runs/linear_swap_v1'
NS=[225,360,405,450,495,630,810,900,930,972,1080,1350]
LAMBDAS=[0.,1e-8,1e-6,1e-5,1e-4,1e-3,1e-2]
SETTINGS=[(name,lam,scale) for name,scale in [('raw',30301.),('mean',1.)] for lam in LAMBDAS]
CPS=[8000,32000,128000]
SPEC=dict(d=30,k=15,ell=30300,gamma=.001,sigma=.1,n_grid=NS,pools=2,datasets=4,
  settings=SETTINGS,checkpoints=CPS,calibration_count=1024,batch=16,learning_rate=.001,
  optimizer='Adam, no decoupled decay',beta1=.9,beta2=.999,eps=1e-8,initialization=301,
  loss='MSE + lambda_NN/2 * all parameter squares',dtype='float32',
  retained='embedding,QKV,query self-attention,both residuals,both LayerNorms,readout',
  raw='softmax(scores) -> scores; scale sqrt(d) unchanged',
  mean='additional division of scores by ell+1; distinct scale control',
  sampler='exact joint Gaussian sample mean + Bartlett Wishart scatter, no CLT',
  seeds=dict(pool='1101+b',dataset='810000+10000*b+10*n+r',cal_icl='9101+b',cal_idg='10101+b',minibatch='SeedSequence([401,n,b,r,chunk_start])'),
  comparison='matched init/batches/data across swap candidates; NOT same realized contexts as ongoing softmax',
  interpretation='LayerNorm and factorized learning remain nonlinear; kappa crossover not guaranteed a peak',
  purpose='calibration, no final test selection',resource_limit=RESOURCE)
TX=optax.adam(.001,b1=.9,b2=.999,eps=1e-8,eps_root=0.)
LAMS=jnp.array([s[1] for s in SETTINGS]);SCALES=jnp.array([s[2] for s in SETTINGS])

def jsonout(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)
def status(**kw):jsonout(RUN/'status.json',dict(utc=datetime.now(timezone.utc).isoformat(),**kw))
def npout(path,**value):
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**value)
 tmp.replace(path)
def initialize():
 model=make_model(30);p=model.init(jax.random.PRNGKey(301),jnp.zeros((1,121,31)))['params']
 p=jax.tree_util.tree_map(lambda v:jnp.broadcast_to(v,(len(SETTINGS),)+v.shape),p)
 return p,TX.init(p)

@jax.jit
def train_chunk(p,st,G,q,y,indices):
 def update(carry,ids):
  pp,ss=carry
  grad=jax.vmap(jax.grad(objective),in_axes=(0,None,None,None,0,0))(pp,G[ids],q[ids],y[ids],LAMS,SCALES)
  upd,ss=TX.update(grad,ss,pp)
  return (optax.apply_updates(pp,upd),ss),None
 return jax.lax.scan(update,(p,st),indices)[0]
@jax.jit
def predict(p,G,q):return jax.vmap(apply,in_axes=(0,None,None,0))(p,G,q,SCALES)
@jax.jit
def grads(p,G,q,y):return jax.vmap(jax.grad(objective),in_axes=(0,None,None,None,0,0))(p,G,q,y,LAMS,SCALES)
def norms(p):return np.asarray(jax.vmap(norm2)(p))

def evaluated(p,train,cal):
 G,q,y=train
 pred=np.concatenate([np.asarray(predict(p,G[i:i+64],q[i:i+64])) for i in range(0,len(y),64)],axis=1)
 out=dict(train=np.mean((pred.astype(float)-y)**2,axis=1),penalty=.5*np.asarray(LAMS)*norms(p))
 gg=jax.tree_util.tree_map(jnp.zeros_like,p)
 for i in range(0,len(y),64):
  n=len(y[i:i+64]);v=grads(p,G[i:i+64],q[i:i+64],y[i:i+64]);gg=jax.tree_util.tree_map(lambda a,b:a+n/len(y)*b,gg,v)
 out['gradient_norm']=np.sqrt(norms(gg))
 for name,(a,b,c) in cal.items():
  out[name]=np.concatenate([np.asarray(predict(p,a[i:i+64],b[i:i+64])) for i in range(0,len(c),64)],axis=1)
  out[name+'_y']=c
 return out

def summarize():
 rows=[]
 for n in NS:
  for b in range(2):
   for tag in ['ridge']+[str(cp) for cp in CPS]:
    files=[RUN/f'n{n}_pool{b}_data{r}'/f'pred_{tag}.npz' for r in range(4)]
    if not all(f.exists() for f in files):continue
    vs=[dict(np.load(f)) for f in files]
    for split in ['icl','idg']:
     y=vs[0][split+'_y'].astype(float)
     for v in vs:np.testing.assert_array_equal(y,v[split+'_y'])
     pp=np.stack([v[split] for v in vs]).astype(float);avg=pp.mean(axis=0)
     eq=np.mean((pp-y)**2,axis=(0,2));e0=np.mean((avg-y)**2,axis=1);e1=np.mean((pp-avg)**2,axis=(0,2))
     np.testing.assert_allclose(eq,e0+e1,atol=1e-8,rtol=1e-10)
     for j in range(len(eq)):
      variant,lam,scale=SETTINGS[j] if tag!='ridge' else ('ridge',[1e-6,1e-7][j],0.)
      rows.append(dict(n=n,tau=n/900,pool=b,R=4,M=len(y),variant=variant,lambda_value=lam,step=0 if tag=='ridge' else int(tag),
       split=split,train=float(np.mean([v['train'][j] for v in vs])),EQ=float(eq[j]),E0=float(e0[j]),E1=float(e1[j]),
       penalty=0. if tag=='ridge' else float(np.mean([v['penalty'][j] for v in vs])),
       gradient_norm=0. if tag=='ridge' else float(np.mean([v['gradient_norm'][j] for v in vs]))))
 if rows:
  path=ROOT/'results/tables/linear_swap_v1.csv';tmp=path.with_suffix('.tmp')
  with tmp.open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
  tmp.replace(path)

def main(benchmark=False):
 RUN.mkdir(exist_ok=True)
 if not benchmark:
  import msvcrt
  lock=(RUN/'worker.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
  env=environment_record(ROOT)
  env['experiment_sha256']={str(f.relative_to(EXPERIMENT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in EXPERIMENT.rglob('*.py')}
  ef=RUN/'environment.json'
  if ef.exists():
   old=json.loads(ef.read_text());assert all(old[k]==env[k] for k in ['versions','source_sha256','experiment_sha256'])
  else:jsonout(ef,env)
  jsonout(RUN/'config.json',SPEC)
 template=initialize();pool=make_task_pool(30,15,1101)
 if benchmark:
  G,q,y=sample(900,30,30300,.1,810000,pool);G,q,y=map(jnp.asarray,(G,q,y))
  rng=np.random.default_rng(401);ids=np.array([rng.choice(900,16,replace=False) for _ in range(1000)])
  p,st=template;a=time.perf_counter();p,st=train_chunk(p,st,G,q,y,jnp.array(ids));jax.block_until_ready(p);compile_s=time.perf_counter()-a
  a=time.perf_counter();p,st=train_chunk(p,st,G,q,y,jnp.array(ids));jax.block_until_ready(p);sec=(time.perf_counter()-a)/1000
  out=dict(resource=RESOURCE,compile_and_1000_seconds=compile_s,seconds_per_update_14_settings=sec,training_hours_96_datasets=sec*96*128000/3600,
    train_mse=np.mean((np.asarray(predict(p,G,q))-np.asarray(y))**2,axis=1).tolist())
  jsonout(RUN/'benchmark.json',out);print(json.dumps(out),flush=True);return
 for b in range(2):
  pool=make_task_pool(30,15,1101+b)
  cal={name:sample(1024,30,30300,.1,seed+b,None if name=='icl' else pool) for name,seed in [('icl',9101),('idg',10101)]}
  for n in NS:
   for r in range(4):
    folder=RUN/f'n{n}_pool{b}_data{r}';folder.mkdir(exist_ok=True)
    if (folder/'pred_128000.npz').exists():continue
    G,q,y=sample(n,30,30300,.1,810000+10000*b+10*n+r,pool)
    meta=dict(pool_hash=array_hash(pool),data_hash=[array_hash(v) for v in (G,q,y)],calibration_hash={name:[array_hash(v) for v in z] for name,z in cal.items()})
    if (folder/'data.json').exists():assert json.loads((folder/'data.json').read_text())==meta
    else:jsonout(folder/'data.json',meta)
    if not (folder/'pred_ridge.npz').exists():
     H=reduced_features(G,q,30,30300);u,s,vt=np.linalg.svd(H,full_matrices=False)
     ps=np.stack([vt.T@((s/(s*s+n*lam/30))*(u.T@y)) for lam in [1e-6,1e-7]])
     vals=dict(train=np.mean((ps@H.T-y)**2,axis=1))
     for name,(cg,cq,cy) in cal.items():vals[name]=ps@reduced_features(cg,cq,30,30300).T;vals[name+'_y']=cy
     npout(folder/'pred_ridge.npz',**vals)
    p,st=template;start=0
    for cp in reversed(CPS):
     if (folder/f'pred_{cp}.npz').exists():
      p,st=serialization.from_bytes(template,(folder/f'state_{cp}.bin').read_bytes());start=cp;break
    Gj,qj,yj=map(jnp.asarray,(G,q,y))
    for end in CPS:
     if end<=start:continue
     for s0 in range(start,end,1000):
      if s0%8000==0:status(state='running',n=n,tau=n/900,pool=b,dataset=r,step=s0,target=end,completed=len(list(RUN.glob('*/pred_128000.npz'))),total=96)
      rng=np.random.default_rng(np.random.SeedSequence([401,n,b,r,s0]))
      ids=np.array([rng.choice(n,16,replace=False) for _ in range(min(1000,end-s0))])
      p,st=train_chunk(p,st,Gj,qj,yj,jnp.array(ids))
     assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(p)),'Nonfinite parameters'
     tmp=folder/'state.tmp';tmp.write_bytes(serialization.to_bytes((p,st)));tmp.replace(folder/f'state_{end}.bin')
     vals=evaluated(p,(G,q,y),cal);npout(folder/f'pred_{end}.npz',**vals)
     print(f'n={n} pool={b} data={r} step={end} train_range={vals["train"].min():.6g},{vals["train"].max():.6g}',flush=True)
     start=end
   summarize()
 summarize();status(state='complete',completed=96,total=96)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--benchmark',action='store_true');args=parser.parse_args()
 try:main(args.benchmark)
 except Exception:
  if RUN.exists():jsonout(RUN/'failure.json',dict(error=traceback.format_exc()))
  raise