"""Calibration-only reduced-linear AdamW screening; no final-test tuning.
Run --benchmark first, then run without flags. Re-running resumes checkpoints.
"""
import os
os.environ['JAX_PLATFORMS']='cpu'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys,time,json,argparse,traceback,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from flax import serialization
from softmax_icl.linear_probe import sufficient_data,ridge,theory
from softmax_icl.linear_optim import initialize,train_chunk
from softmax_icl.data import make_task_pool,array_hash
from softmax_icl.provenance import environment_record
from datetime import datetime,timezone

RUN=ROOT/'runs/linear_adamw_calibration_v1'
GRID=[225,360,450,630,810,900,930,972,1080,1350]
DECAYS=[0.,1e-6,1e-5,1e-4,1e-3,1e-2]
SETTINGS=[(lr,wd) for lr in [1e-3,1e-4] for wd in DECAYS]
CPS=[8000,32000,128000]
SPEC=dict(d=30,k=15,ell=30300,gamma=.001,sigma=.1,n_grid=GRID,pools=2,datasets=4,
    eval_count=2048,checkpoints=CPS,batch_size=16,settings=SETTINGS,ridge_lambdas=[1e-6,1e-7],
    initialization='zero P',dtype='float64',purpose='calibration; final test not generated',
    sampler='exact Gaussian conditional sufficient statistics; no CLT',
    seeds=dict(pool='1101+b',dataset='210000+10000*b+10*n+r',
    calibration_icl='3101+b',calibration_idg='4101+b',minibatch='SeedSequence([501,n,b,r,chunk_start])'),
    optimizer=dict(name='AdamW',beta1=.9,beta2=.999,eps=1e-8,eps_root=0.,decay_mask='all P'),
    parameterization='direct P of dimension d(d+1), C-order x_query outer v',
    batch_sampling='without replacement within batch; same indices for all optimizer settings')

def savejson(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)
def status(**kw):savejson(RUN/'status.json',dict(utc=datetime.now(timezone.utc).isoformat(),**kw))
def savedata(path,**values):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    tmp.replace(path)
def caldata(pool,b):
    return {name:sufficient_data(2048,30,30300,.1,seed+b,None if name=='icl' else pool)
            for name,seed in [('icl',3101),('idg',4101)]}
def evaluate(p,H,y,cal):
    p=np.atleast_2d(np.asarray(p));out={'train':np.mean((p@H.T-y)**2,axis=1),'parameter_norm':np.linalg.norm(p,axis=1)}
    for name,(x,t) in cal.items():out[name]=p@x.T;out[name+'_y']=t
    return out

def summarize():
    rows=[]
    for n in GRID:
      for b in range(2):
       for tag in ['ridge']+[str(cp) for cp in CPS]:
        files=[RUN/f'n{n}_pool{b}_data{r}'/f'pred_{tag}.npz' for r in range(4)]
        if not all(f.exists() for f in files):continue
        vals=[dict(np.load(f)) for f in files]
        for name in ['icl','idg']:
         y=vals[0][name+'_y']
         for v in vals:np.testing.assert_array_equal(v[name+'_y'],y)
         pred=np.stack([v[name] for v in vals]);avg=pred.mean(axis=0)
         eq=np.mean((pred-y)**2,axis=(0,2));e0=np.mean((avg-y)**2,axis=1);e1=np.mean((pred-avg)**2,axis=(0,2))
         np.testing.assert_allclose(eq,e0+e1,atol=1e-10,rtol=1e-12)
         for j in range(len(eq)):
          lr,wd=SETTINGS[j] if tag!='ridge' else (0.,0.)
          rows.append(dict(n=n,tau=n/900,pool=b,R=4,M=2048,split=name,method='ridge' if tag=='ridge' else 'adamw',
             step=0 if tag=='ridge' else int(tag),lr=lr,decay=wd,ridge_lambda=[1e-6,1e-7][j] if tag=='ridge' else 0.,
             train=float(np.mean([v['train'][j] for v in vals])),EQ=float(eq[j]),E0=float(e0[j]),E1=float(e1[j])))
    if rows:
      file=ROOT/'results/tables/linear_adamw_calibration_v1.csv';tmp=file.with_suffix('.tmp')
      with tmp.open('w',newline='') as f:
       w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
      tmp.replace(file)
    return rows

def main(benchmark=False):
    RUN.mkdir(exist_ok=True)
    if not benchmark:
      import msvcrt
      lock=(RUN/'worker.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
      env=environment_record(ROOT);envfile=RUN/'environment.json'
      if envfile.exists():
       old=json.loads(envfile.read_text());assert old['source_sha256']==env['source_sha256'] and old['versions']==env['versions'],'Source or environment changed'
      else:savejson(envfile,env)
      savejson(RUN/'config.json',SPEC)
    lr=jnp.array([s[0] for s in SETTINGS]);wd=jnp.array([s[1] for s in SETTINGS])
    pool=make_task_pool(30,15,1101)
    if benchmark:
      H,y=sufficient_data(900,30,30300,.1,210000,pool);p,st=initialize(930,12)
      rng=np.random.default_rng(501);ids=np.array([rng.choice(900,16,replace=False) for _ in range(1000)])
      a=time.perf_counter();p,st=train_chunk(p,st,jnp.array(H),jnp.array(y),jnp.array(ids),lr,wd);p.block_until_ready();compile_s=time.perf_counter()-a
      a=time.perf_counter()
      for _ in range(3):p,st=train_chunk(p,st,jnp.array(H),jnp.array(y),jnp.array(ids),lr,wd)
      p.block_until_ready();sec=(time.perf_counter()-a)/3000
      out=dict(seconds_per_update_12_settings=sec,compile_and_1000_seconds=compile_s,
        estimated_80_datasets_128k_hours=sec*80*128000/3600,train_mse=np.mean((np.asarray(p)@H.T-y)**2,axis=1).tolist())
      savejson(RUN/'benchmark.json',out);print(json.dumps(out),flush=True);return
    for b in range(2):
      pool=make_task_pool(30,15,1101+b);cal=caldata(pool,b)
      for n in GRID:
       for r in range(4):
        folder=RUN/f'n{n}_pool{b}_data{r}';folder.mkdir(exist_ok=True)
        if (folder/f'pred_{CPS[-1]}.npz').exists():continue
        H,y=sufficient_data(n,30,30300,.1,210000+10000*b+10*n+r,pool)
        meta=dict(pool_hash=array_hash(pool),H_hash=array_hash(H),y_hash=array_hash(y),
            calibration_hash={k:[array_hash(x),array_hash(t)] for k,(x,t) in cal.items()})
        if (folder/'data.json').exists():assert json.loads((folder/'data.json').read_text())==meta
        else:savejson(folder/'data.json',meta)
        if not (folder/'pred_ridge.npz').exists():
         u,s,vt=np.linalg.svd(H,full_matrices=False)
         ps=np.stack([vt.T@((s/(s*s+n*lam/30))*(u.T@y)) for lam in [1e-6,1e-7]])
         savedata(folder/'pred_ridge.npz',**evaluate(ps,H,y,cal))
        p,st=initialize(930,12);start=0
        for cp in reversed(CPS):
         if (folder/f'pred_{cp}.npz').exists():
          p,st=serialization.from_bytes((p,st),(folder/f'state_{cp}.bin').read_bytes());start=cp;break
        xj=jnp.array(H);yj=jnp.array(y)
        for end in CPS:
         if end<=start:continue
         status(state='running',n=n,tau=n/900,pool=b,dataset=r,start=start,target=end,
            completed=len(list(RUN.glob('*/pred_128000.npz'))),total=80)
         for s0 in range(start,end,1000):
          rng=np.random.default_rng(np.random.SeedSequence([501,n,b,r,s0]))
          ids=np.array([rng.choice(n,16,replace=False) for _ in range(min(1000,end-s0))])
          p,st=train_chunk(p,st,xj,yj,jnp.array(ids),lr,wd)
         pp=np.asarray(p);assert np.isfinite(pp).all(),'Nonfinite parameters'
         (folder/f'state_{end}.bin').write_bytes(serialization.to_bytes((p,st)))
         values=evaluate(pp,H,y,cal);savedata(folder/f'pred_{end}.npz',**values)
         print(f'n={n} pool={b} data={r} step={end} train_range={values["train"].min():.5g},{values["train"].max():.5g}',flush=True)
         start=end
       summarize()
    summarize();status(state='complete',completed=80,total=80)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark',action='store_true');args=parser.parse_args()
    try:main(args.benchmark)
    except Exception:
      if RUN.exists():savejson(RUN/'failure.json',dict(error=traceback.format_exc()))
      raise