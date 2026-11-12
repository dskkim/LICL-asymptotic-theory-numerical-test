"""Isolated adapter to validated v3 solvers; original inputs are read-only."""
import os,sys,json,time,shutil,hashlib
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/ridge_statistics_stationarity_v3/scripts'))
import variable_projection as vp
import projected_newton as pn
import certify_stationarity as cs
import architecture as arch
from variable_projection import np,FullTask as OldTask,save_json,save_npz,load,fingerprint,H,cho_factor,cho_solve
from main_support import cached_data
CFG=json.loads((EXP/'config.json').read_text());RUN=ROOT/'runs/stationary_full_sweep_v4';OLD=ROOT/'runs/full_linear_fig5a_main_v1';V3=ROOT/'runs/ridge_statistics_stationarity_v3'
assert CFG['d']==vp.D and CFG['ell']==vp.ELL and CFG['lambda_nn']==vp.LNN
RUN.mkdir(parents=True,exist_ok=True)
# init_full stores a cache in arch.RUN; isolate it from previous studies.
arch.RUN=RUN/'initializations';arch.RUN.mkdir(exist_ok=True)
for s in [301,302]:
 src=V3/'B'/f'original_initialization_{s}.npz';dst=arch.RUN/src.name
 if src.exists() and not dst.exists():shutil.copy2(src,dst)
LIMIT=datetime.fromisoformat(CFG['compute_deadline']).timestamp()
JOB_LIMIT=LIMIT
class Deadline(Exception):pass

def checktime():
 if time.time()>=min(LIMIT,JOB_LIMIT):raise Deadline('absolute or per-job compute deadline')

def data(n,b,r=None,sp=None):
 checktime();pool=np.random.default_rng(CFG['pool_seed_base']+b).normal(size=(CFG['k'],CFG['d']))
 if sp:
  name=f'eval_pool{b}_{sp}.npz';seed=CFG[sp+'_seed_base']+b;n=CFG['evaluation_M'];pool=None if sp=='icl' else pool
 else:name=f'n{n}_pool{b}_data{r}/data.npz';seed=CFG['dataset_seed_base']+10000*b+100*n+r
 path=OLD/name if (OLD/name).exists() else RUN/'data'/name
 cached_data(path,n,seed,pool,CFG);z=load(path);assert str(z['hash'])==fingerprint(tuple(z[k] for k in ['G','q','y']))
 return z,path

class Task(OldTask):
 def __init__(self,n,b,r,variant):
  self.name=f'n{n}_pool{b}_data{r}';self.variant=variant;self.mask=arch.mask_for(variant);self.n=n;self.b=b;self.r=r
  z,path=data(n,b,r);self.G=z['G'].astype(float);self.q=z['q'].astype(float);self.y=z['y'].astype(float);self.hash=str(z['hash']);self.ev={};self.sources={'train':str(path)}
  for sp in ['icl','idg']:
   z,path=data(n,b,sp=sp);self.ev[sp]=(z['G'].astype(float),z['q'].astype(float),z['y'].astype(float),str(z['hash']));self.sources[sp]=str(path)
 def metrics(self,*a,**kw):checktime();return super().metrics(*a,**kw)

BaseConditional=vp.Conditional
class Conditional(BaseConditional):
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw)
  import psutil
  psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 def evaluate(self,x):checktime();return super().evaluate(x)

vp.FullTask=Task;vp.Conditional=Conditional;cs.FullTask=Task;cs.Conditional=Conditional
# projected_newton historically hardcodes pool0/data0: bind current job explicitly.

def source(n,b,r,seed=301):
 if seed==301 and n==630:
  marker=V3/'C'/f'n630_pool{b}_data{r}_full.json'
  if marker.exists():return Path(json.loads(marker.read_text())['source'])
 if b==r==0:
  name={450:'varpro',630:'projected',900:'projected'}[n] if n in [450,630,900] else None
  if seed==302 and n==630:name='varpro'
  if name:
   path=V3/'B'/f'{name}_full_n{n}_seed{seed}'
   if (path/'status.json').exists() and json.loads((path/'status.json').read_text()).get('converged'):return path
 return None

def validate_endpoint(path,t):
 s=json.loads((path/'status.json').read_text());z=load(path/'predictions.npz');assert s['converged'];assert str(z['train_hash'])==t.hash
 v=load(path/'latest.npz')['full_parameters'];rec,pp=t.metrics(v[t.mask],0,0)
 assert rec['gradient_relative_to_penalty']<CFG['gradient_relative']
 for sp in t.ev:
  assert str(z[sp+'_hash'])==t.ev[sp][3];np.testing.assert_allclose(z[sp],pp[sp],rtol=1e-10,atol=1e-10)
 for key in ['iteration','seconds','icl_prediction_change_RMS','idg_prediction_change_RMS']:
  if key in s:rec[key]=s[key]
 return rec

def ridge(t,jd):
 path=jd/'ridge.npz'
 if path.exists():assert str(load(path)['train_hash'])==t.hash;return
 h=H(dict(G=t.G,q=t.q));a=t.n*CFG['lambda_theory']/CFG['d']
 g=h.T@cho_solve(cho_factor(h@h.T+a*np.eye(t.n)),t.y) if t.n<930 else cho_solve(cho_factor(h.T@h+a*np.eye(930)),h.T@t.y)
 residual=np.linalg.norm(h.T@(h@g-t.y)+a*g)/max(np.linalg.norm(h.T@t.y),1e-12);assert residual<1e-8
 pp={sp:H(dict(G=G,q=q))@g for sp,(G,q,y,hsh) in t.ev.items()}
 save_npz(path,Gamma=g,train_hash=t.hash,train_mse=np.mean((h@g-t.y)**2),normal_residual=residual,**pp,**{s+'_hash':t.ev[s][3] for s in t.ev})

def job(n,b,r,seed=301):
 global JOB_LIMIT
 import psutil
 start=time.time();JOB_LIMIT=min(LIMIT,start+CFG['max_job_seconds']);jd=RUN/'jobs'/f'n{n}_pool{b}_data{r}_seed{seed}';jd.mkdir(parents=True,exist_ok=True)
 if (jd/'accepted.json').exists():
  accepted=json.loads((jd/'accepted.json').read_text());validate_endpoint(Path(accepted['source']),Task(n,b,r,'full'));return accepted
 canonical=f'varpro_full_n{n}_seed{seed}'+(f'_pool{b}_data{r}' if b or r else '')
 prior_paths=[jd/canonical/'latest.npz',jd/f'projected_full_n{n}_seed{seed}'/'latest.npz']
 prior_seconds=sum(float(load(p).get('seconds',0)) for p in prior_paths if p.exists())
 t=Task(n,b,r,'full');ridge(t,jd);save_json(jd/'inputs.json',dict(sources=t.sources,train_hash=t.hash,eval_hashes={s:t.ev[s][3] for s in t.ev},lambda_nn=CFG['lambda_nn']))
 reuse=source(n,b,r,seed)
 if reuse:rec=validate_endpoint(reuse,t);out=reuse
 else:
  vp.NEW=jd;pn.NEW=jd;pn.FullTask=lambda nn,bb,rr,variant:Task(nn,b,r,variant);pn.Conditional=Conditional
  vp.fit('full',seed,325 if n>=855 else 1000,n=n,cpus=tuple(CFG['cpus']),pool=b,dataset=r,optimizer_gtol=1e-8,require_optimizer_gtol=True)
  out=jd/(f'varpro_full_n{n}_seed{seed}'+(f'_pool{b}_data{r}' if b or r else ''))
  s=json.loads((out/'status.json').read_text())
  if not s['converged']:
   if not cs.certify(out,n,'full',seed,b,r):
    # Newton receives the actual learned factors. Alias is local to this job.
    alias=jd/f'varpro_full_n{n}_seed{seed}'
    if alias!=out:
     alias.mkdir(exist_ok=True);shutil.copy2(out/'latest.npz',alias/'latest.npz')
    pn.fit('full',seed,n=n,maxiter=100,cpus=tuple(CFG['cpus']));out=jd/f'projected_full_n{n}_seed{seed}'
    if not json.loads((out/'status.json').read_text())['converged']:cs.certify(out,n,'full',seed,b,r)
  if not json.loads((out/'status.json').read_text())['converged']:
   save_json(jd/'failed.json',dict(reason='stationarity_not_certified',source=str(out),seconds=time.time()-start));return None
  rec=validate_endpoint(out,t)
 proc=psutil.Process();record=dict(n=n,tau=n/900,pool=b,dataset=r,seed=seed,source=str(out),reused=bool(reuse),wall_seconds=prior_seconds+time.time()-start,prior_checkpoint_seconds=prior_seconds,peak_rss_bytes=getattr(proc.memory_info(),'peak_wset',proc.memory_info().rss),train_hash=t.hash,**rec)
 save_json(jd/'accepted.json',record);return record
