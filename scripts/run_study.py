"""Run pilot first; main workers require a persisted passing pilot gate."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,argparse,json,time,subprocess,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import psutil
from licl.training.study import Study, normalize_model
from licl.runtime.storage import save_json
from licl.runtime.locking import lock

def validate(st):
 from licl.training.data.compression import compress
 from licl.model.affine import pred,unpack_full
 from licl.model.bias_free import predict,full_grad
 from licl.training.optimization.bias_free import Curvature
 from licl.training.optimization.variable_projection import Conditional
 from licl.training.optimization.schur import reduced_hessian
 c=st.c;rng=np.random.default_rng(20261124);Z=rng.normal(size=(2,c['ell']+1,31))*.1;Z[:,-1,-1]=0;G,q=compress(Z);v=st.init_affine()*.05
 Q,K,V,r,b=unpack_full(v);aug=np.concatenate([Z,np.ones((*Z.shape[:-1],1))],axis=-1)
 literal=np.einsum('nh,nlh,nlk,k->n',aug[:,-1]@Q,aug@K,aug@V,r)/np.sqrt(30)+b
 np.testing.assert_allclose(pred(v,G.astype(float),q.astype(float),scale=c['affine_scale']),literal,rtol=1e-5,atol=1e-9)
 bQ=rng.normal(size=(31,31))*.03;bK=rng.normal(size=(31,31))*.03;bv=rng.normal(size=31)*.03
 lit=np.einsum('nh,nlh,nl->n',Z[:,-1]@bQ,Z@bK,Z@bv)/c['ell']
 np.testing.assert_allclose(predict(bQ,bK,bv,G[:,:31,:31],q[:,:31],c['bias_free_scale']),lit,rtol=1e-5,atol=1e-9)
 y=rng.normal(size=2);f,J=pred(v,G.astype(float),q.astype(float),True,c['affine_scale']);errors=[]
 for _ in range(3):
  dx=rng.normal(size=len(v));dx/=np.linalg.norm(dx);eps=1e-5
  fd=(pred(v+eps*dx,G.astype(float),q.astype(float),scale=c['affine_scale'])-pred(v-eps*dx,G.astype(float),q.astype(float),scale=c['affine_scale']))/(2*eps)
  errors.append(float(np.linalg.norm(fd-J@dx)/max(np.linalg.norm(fd),1e-14)))
 assert max(errors)<1e-6
 save_json(st.run/'scale_validation.json',dict(passed=True,ell=c['ell'],affine_scale=c['affine_scale'],bias_free_scale=c['bias_free_scale'],affine_directional_gradient_errors=errors,forward='Explicit last-query tokens vs compressed moments, float32 cache tolerance'))

def worker(st,model):
 gate=json.loads((st.run/'pilot_gate.json').read_text());assert gate['passed']
 cpus={'affine_full':[4,5],'theory_full':[6,7],'reduced_linear_attention':[2,3]}[model];psutil.Process().cpu_affinity(cpus);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 with lock(st.run/model/'worker.lock',False):
  for recovery in [False,True]:
   for n in [630,450,900,270,360,540,720,810,1080,1170,1260,990]:
    for b in range(st.c['B']):
     for r in range(st.c['R']):
      out=st.run/model/st.key(n,b,r)
      if (out/'accepted.json').exists():continue
      if (st.run/'PAUSE_REQUESTED').exists():save_json(st.run/model/'status.json',dict(state='paused',updated=time.time()));return
      if time.time()>gate['main_deadline']:save_json(st.run/model/'status.json',dict(state='time_limit',updated=time.time()));return
      if not recovery and (out/'first_pass.json').exists():continue
      if recovery and (out/'recovery_done.json').exists():continue
      used=json.loads((out/'budget.json').read_text()).get('active_seconds_used',0) if (out/'budget.json').exists() else 0
      remain=st.c['recovery_cap_seconds']-used
      if remain<=5:save_json(out/'recovery_done.json',dict(certified=False,reason='active budget exhausted'));continue
      seconds=min(remain,st.c['first_pass_seconds'] if not recovery else remain,gate['main_deadline']-time.time())
      save_json(st.run/model/'status.json',dict(state='running',job=st.key(n,b,r),recovery=recovery,pid=os.getpid(),updated=time.time()))
      try:
       result=st.job(model,n,b,r,seconds);save_json(out/('recovery_done.json' if recovery else 'first_pass.json'),dict(certified=result['certified'],updated=time.time()))
      except Exception:save_json(out/'failure.json',dict(traceback=traceback.format_exc(),updated=time.time()))
  count=len(list((st.run/model).glob('n*/accepted.json')));save_json(st.run/model/'status.json',dict(state='complete' if count==192 else 'needs_diagnosis',accepted=count,total=192,updated=time.time()))

def supervise(st):
 with lock(st.run/'supervisor.lock',False):
  tries={m:[] for m in ['affine_full','theory_full','reduced_linear_attention']};children={};logs=[]
  while True:
   if (st.run/'PAUSE_REQUESTED').exists():return
   all_done=True
   for m in tries:
    p=st.run/m/'status.json';status=json.loads(p.read_text()) if p.exists() else {}
    if status.get('state') in ['complete','needs_diagnosis','time_limit','paused']:continue
    all_done=False
    if m in children and children[m].poll() is None:continue
    tries[m]=[t for t in tries[m] if time.time()-t<600]
    if len(tries[m])>=3:save_json(p,dict(state='needs_diagnosis',reason='3 exits in 10min'));continue
    # Process inventory protects against duplicate workers after supervisor restart.
    found=False
    for proc in psutil.process_iter(['cmdline']):
     a=proc.info['cmdline'] or []
     if any(x.replace('\\','/').endswith('scripts/run_study.py') for x in a) and '--mode' in a and 'worker' in a and m in a:found=True;break
    if found:continue
    (st.run/m).mkdir(exist_ok=True);stamp=int(time.time());o=(st.run/m/f'worker_{stamp}.log').open('ab');e=(st.run/m/f'error_{stamp}.log').open('ab');logs.extend([o,e])
    children[m]=subprocess.Popen([sys.executable,'-B','-u',__file__,'--config',str(st.config_path),'--mode','worker','--model',m],cwd=ROOT,stdout=o,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW);tries[m].append(time.time())
   save_json(st.run/'supervisor_status.json',dict(state='complete' if all_done else 'watching',updated=time.time()))
   if all_done:return
   time.sleep(20)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,default=ROOT/'configs/ell9810_b4r4.json');ap.add_argument('--mode',choices=['pilot','pilot-model','worker','supervise'],default='pilot');ap.add_argument('--model',type=normalize_model,choices=['affine_full','theory_full','reduced_linear_attention']);ap.add_argument('--start-if-pass',action='store_true');a=ap.parse_args();st=Study(ROOT,a.config)
 if a.mode=='worker':worker(st,a.model);return
 if a.mode=='supervise':supervise(st);return
 if a.mode=='pilot-model':
  psutil.Process().cpu_affinity([4,5] if a.model=='affine_full' else [6,7]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
  with lock(st.run/a.model/'worker.lock',False):
   result=st.job(a.model,630,0,0,st.c['pilot_seconds']);save_json(st.run/f'pilot_{a.model}.json',result)
  return
 with lock(st.run/'pilot.lock',False):
  st.write_status('pilot_validation');validate(st);st.write_status('pilot_data');t=time.monotonic();z,ev=st.inputs(630,0,0);save_json(st.run/'data_benchmark.json',dict(seconds=time.monotonic()-t,n=630,evaluation_M=4096,ell=st.c['ell'],train_hash=str(z['hash'])))
  rr=st.ridge(630,0,0,z,ev);st.write_status('pilot_training');jobs=[]
  for m in ['affine_full','theory_full']:
   o=(st.run/f'pilot_{m}.log').open('ab');e=(st.run/f'pilot_{m}_error.log').open('ab');p=subprocess.Popen([sys.executable,'-B','-u',__file__,'--config',str(st.config_path),'--mode','pilot-model','--model',m],cwd=ROOT,stdout=o,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW);jobs.append((m,p,o,e))
  for m,p,o,e in jobs:p.wait();o.close();e.close()
  results={}
  for m,p,*_ in jobs:
   path=st.run/f'pilot_{m}.json';results[m]=json.loads(path.read_text()) if path.exists() else dict(certified=False,error='pilot did not finish',exit_code=p.returncode)
  passed=all(r.get('certified') for r in results.values()) and rr['normal_residual']<1e-8
  gate=dict(passed=passed,updated=time.time(),results=results,ridge=rr,main_deadline=time.time()+st.c['main_wall_hours']*3600 if passed else None,main_authorized_conditionally=True)
  save_json(st.run/'pilot_gate.json',gate);st.write_status('pilot_passed' if passed else 'pilot_needs_diagnosis');print(json.dumps(gate,indent=2),flush=True)
  if passed and a.start_if_pass:
   with (st.run/'supervisor.log').open('ab') as o,(st.run/'supervisor_error.log').open('ab') as e:subprocess.Popen([sys.executable,'-B','-u',__file__,'--config',str(st.config_path),'--mode','supervise'],cwd=ROOT,stdout=o,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW)
   st.write_status('main_started')
if __name__=='__main__':main()
