"""Paired softmax explicit-L2 vs AdamW calibration at gamma=0.001.
--benchmark is a separate short timing run. Default run resumes atomic checkpoints.
"""
import os
os.environ['JAX_PLATFORMS']='cpu'
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,time,json,csv,argparse,traceback,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training.train_state import TrainState
from datetime import datetime,timezone
from softmax_icl.model import make_model
from softmax_icl.query_only import apply
from softmax_icl.explicit_l2 import step,squared_norm
from softmax_icl.l2_data import training_data,calibration
from softmax_icl.data import make_task_pool,array_hash
from softmax_icl.provenance import environment_record

RUN=ROOT/'runs/softmax_l2_gamma001_v1'
NS=[360,450,630,900,930,1080]
ARMS=[('adamw',0.,1e-4),('adam',0.,0.),('l2_1e6',1e-6,0.),('l2_1e4',1e-4,0.)]
CPS=[8000,16000,32000]
SPEC=dict(d=30,k=15,ell=30300,alpha=1010,gamma=.001,sigma=.1,n_grid=NS,
    pools=2,datasets=2,arms=ARMS,learning_rate=.001,batch=16,calibration_count=256,checkpoints=CPS,
    beta1=.9,beta2=.999,eps=1e-8,eps_root=0.,dtype='float32',initialization=301,
    loss='MSE + lambda_nn/2 * sum of squares of ALL parameter leaves',
    ridge_lambdas=[1e-6,1e-7],ridge_loss='MSE + lambda_linear/d * ||P||^2',
    seeds=dict(pool='1101+b',dataset='510000+10000*b+10*n+r',cal_icl='6101+b',cal_idg='7101+b',minibatch=401),
    context_chunk=16,paired='identical contexts, init and batch indices across all arms',
    purpose='calibration only, no final test tuning; finite R=2 E1 is noisy',
    deadline_hours=168)

def jsonout(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)
def status(**kw):jsonout(RUN/'status.json',dict(utc=datetime.now(timezone.utc).isoformat(),**kw))
def npout(path,**values):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    tmp.replace(path)
def checkpoint(folder,state,rng,i):
    blob=serialization.msgpack_serialize(dict(state=serialization.to_bytes(state),rng=json.dumps(rng.bit_generator.state),step=i))
    tmp=folder/'latest.tmp';tmp.write_bytes(blob);tmp.replace(folder/'latest.msgpack')
def fresh_state(model,params,decay):
    tx=optax.adamw(.001,b1=.9,b2=.999,eps=1e-8,eps_root=0.,weight_decay=decay)
    return TrainState.create(apply_fn=model.apply,params=params,tx=tx)
@jax.jit
def forward(p,x):return apply(p,x)
@jax.jit
def data_grad(p,x,y):return jax.grad(lambda q:jnp.mean((apply(q,x)-y)**2))(p)

def evaluated(state,x,y,pool,b,lam):
    p=state.params;pred=lambda z:forward(p,z);total=0.;g=jax.tree_util.tree_map(jnp.zeros_like,p)
    for start in range(0,len(y),16):
        xx=x[start:start+16];yy=y[start:start+16];n=len(yy)
        total+=float(np.sum((np.asarray(pred(xx)).astype(float)-yy)**2))
        gb=data_grad(p,xx,yy);g=jax.tree_util.tree_map(lambda a,v:a+(n/len(y))*v,g,gb)
    reggrad=jax.tree_util.tree_map(lambda a,q:a+lam*q,g,p)
    norm=float(squared_norm(p));out=dict(train=total/len(y),norm_squared=norm,penalty=.5*lam*norm,
        objective=total/len(y)+.5*lam*norm,data_gradient_norm=float(jnp.sqrt(squared_norm(g))),
        objective_gradient_norm=float(jnp.sqrt(squared_norm(reggrad))))
    for name,seed in [('icl',6101),('idg',7101)]:
        yy,_,pp,hh=calibration(256,30300,30,.1,seed+b,None if name=='icl' else pool,pred)
        out[name]=pp;out[name+'_y']=yy;out[name+'_hash']=hh
    return out

def summarize():
    rows=[]
    for n in NS:
     for b in range(2):
      for name,_,_ in ARMS:
       for cp in CPS:
        paths=[RUN/f'n{n}_pool{b}_data{r}'/name/f'pred_{cp}.npz' for r in range(2)]
        if not all(f.exists() for f in paths):continue
        vs=[dict(np.load(f)) for f in paths]
        for split in ['icl','idg']:
         y=vs[0][split+'_y'].astype(float)
         assert np.array_equal(y,vs[1][split+'_y']) and vs[0][split+'_hash']==vs[1][split+'_hash']
         pp=np.stack([v[split] for v in vs]).astype(float)
         eq=np.mean((pp-y)**2);e0=np.mean((pp.mean(axis=0)-y)**2);e1=np.mean(pp.var(axis=0))
         np.testing.assert_allclose(eq,e0+e1,atol=1e-10,rtol=1e-10)
         rows.append(dict(n=n,tau=n/900,pool=b,R=2,M=256,method=name,step=cp,split=split,
          train=float(np.mean([v['train'] for v in vs])),penalty=float(np.mean([v['penalty'] for v in vs])),
          objective_gradient_norm=float(np.mean([v['objective_gradient_norm'] for v in vs])),EQ=eq,E0=e0,E1=e1))
    if rows:
     path=ROOT/'results/tables/softmax_l2_gamma001_v1.csv';tmp=path.with_suffix('.tmp')
     with tmp.open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
     tmp.replace(path)

def main(benchmark):
    RUN.mkdir(exist_ok=True)
    if not benchmark:
        import msvcrt
        lock=(RUN/'worker.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        env=environment_record(ROOT);ef=RUN/'environment.json'
        if ef.exists():
            old=json.loads(ef.read_text());assert old['source_sha256']==env['source_sha256'] and old['versions']==env['versions'],'Source/environment changed'
        else:jsonout(ef,env)
        jsonout(RUN/'config.json',SPEC)
    model=make_model(30);params=model.init(jax.random.PRNGKey(301),jnp.zeros((1,121,31)))['params']
    if benchmark:
        pool=make_task_pool(30,15,1101);a=time.perf_counter()
        x,y,_,_=training_data(1080,30300,30,.1,510000,pool);data_s=time.perf_counter()-a
        timings=[]
        for name,lam,wd in ARMS:
            state=fresh_state(model,params,wd);rng=np.random.default_rng(401)
            state,loss=step(state,x[:16],y[:16],lam);jax.block_until_ready(loss)
            a=time.perf_counter()
            for _ in range(100):
                ids=rng.choice(len(y),16,replace=False);state,loss=step(state,x[ids],y[ids],lam)
            jax.block_until_ready(loss);sec=(time.perf_counter()-a)/100
            timings.append(dict(arm=name,seconds_per_update=sec,loss=[float(z) for z in loss]))
        estimate=sum(t['seconds_per_update'] for t in timings)*len(NS)*2*2*32000/3600
        out=dict(data_generation_seconds=data_s,timings=timings,training_hours=estimate,with_25percent_margin_hours=estimate*1.25)
        jsonout(RUN/'benchmark.json',out);print(json.dumps(out),flush=True);return
    deadlinefile=RUN/'deadline.json'
    if not deadlinefile.exists():jsonout(deadlinefile,dict(unix_deadline=time.time()+168*3600))
    deadline=json.loads(deadlinefile.read_text())['unix_deadline']
    total=len(NS)*2*2*len(ARMS)
    for target in [16000,32000]:
     for n in NS:
      for b in range(2):
       pool=make_task_pool(30,15,1101+b)
       for r in range(2):
        base=RUN/f'n{n}_pool{b}_data{r}';base.mkdir(exist_ok=True)
        if all((base/name/f'pred_{target}.npz').exists() for name,_,_ in ARMS):continue
        if time.time()>deadline:
            summarize();status(state='time_limit',completed=len(list(RUN.glob('*/*/pred_32000.npz'))),total=total);return
        status(state='generating_data',n=n,pool=b,dataset=r,target=target,total=total)
        x,y,H,digest=training_data(n,30300,30,.1,510000+10000*b+10*n+r,pool)
        meta=dict(data_hash=digest,pool_hash=array_hash(pool))
        if (base/'data.json').exists():assert json.loads((base/'data.json').read_text())==meta
        else:jsonout(base/'data.json',meta)
        if not (base/'ridge.npz').exists():
            u,s,vt=np.linalg.svd(H,full_matrices=False)
            ps=np.stack([vt.T@((s/(s*s+n*lam/30))*(u.T@y)) for lam in [1e-6,1e-7]])
            vals=dict(train=np.mean((ps@H.T-y)**2,axis=1),lambdas=np.array([1e-6,1e-7]))
            for name,seed in [('icl',6101),('idg',7101)]:
                yy,hh,_,ha=calibration(256,30300,30,.1,seed+b,None if name=='icl' else pool)
                vals[name]=ps@hh.T;vals[name+'_y']=yy;vals[name+'_hash']=ha
            npout(base/'ridge.npz',**vals)
        del H
        for name,lam,wd in ARMS:
            folder=base/name;folder.mkdir(exist_ok=True)
            if (folder/f'pred_{target}.npz').exists():continue
            state=fresh_state(model,params,wd);rng=np.random.default_rng(401);start=0
            if (folder/'latest.msgpack').exists():
                rec=serialization.msgpack_restore((folder/'latest.msgpack').read_bytes())
                state=serialization.from_bytes(state,rec['state']);rng.bit_generator.state=json.loads(rec['rng']);start=rec['step']
            if start in CPS and not (folder/f'pred_{start}.npz').exists():npout(folder/f'pred_{start}.npz',**evaluated(state,x,y,pool,b,lam))
            for i in range(start+1,target+1):
                if (i-1)%1000==0:
                    status(state='running',n=n,tau=n/900,pool=b,dataset=r,arm=name,step=i-1,target=target,
                        completed=len(list(RUN.glob('*/*/pred_32000.npz'))),total=total)
                    if time.time()>deadline:
                        summarize();status(state='time_limit',completed=len(list(RUN.glob('*/*/pred_32000.npz'))),total=total);return
                ids=rng.choice(n,16,replace=False);state,loss=step(state,x[ids],y[ids],lam)
                if i%100==0 and not np.isfinite(float(loss[0])):raise ValueError('Nonfinite objective')
                if i%1000==0:checkpoint(folder,state,rng,i)
                if i in CPS:
                    values=evaluated(state,x,y,pool,b,lam);npout(folder/f'pred_{i}.npz',**values)
                    print(f'n={n} pool={b} data={r} arm={name} step={i} train={values["train"]:.6g} penalty={values["penalty"]:.6g}',flush=True)
        del x,y;gc.collect();summarize()
    summarize();status(state='complete',completed=total,total=total)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark',action='store_true');args=parser.parse_args()
    try:main(args.benchmark)
    except Exception:
        if RUN.exists():jsonout(RUN/'failure.json',dict(error=traceback.format_exc()))
        raise