"""Gated, independently checkpointed n630 architecture pilot, one pool per worker."""
from variable_projection import *
from certify_stationarity import certify
import argparse
import os, msvcrt

def run(pool,R=4):
 root=NEW.parent/'C';root.mkdir(parents=True,exist_ok=True);status=root/f'pool{pool}_status.json';cpus=(4,5) if pool==0 else (6,7)
 lock=open(root/f'pool{pool}.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
 msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 gates=[NEW/'projected_full_n630_seed301/status.json',NEW/'varpro_full_n630_seed302/status.json',NEW/'varpro_both_n630_seed301/status.json']
 assert all(json.loads(p.read_text())['converged'] for p in gates),'Stationarity gate has not passed'
 # Reuse verified same-init n630 endpoints instead of repeating their training.
 reused={'full':NEW/'projected_full_n630_seed301','both':NEW/'varpro_both_n630_seed301'};completed=0
 for r in range(R):
  for variant in ['both','no_bias','value_x_zero','full']:
   marker=root/f'n630_pool{pool}_data{r}_{variant}.json'
   if marker.exists() and json.loads(marker.read_text()).get('converged'):completed+=1;continue
   source=reused.get(variant) if pool==0 and r==0 else None
   if source is None:
    source=NEW/(f'varpro_C_{variant}_n630_seed301'+(f'_pool{pool}_data{r}' if pool or r else ''))
    js=dict(state='running',pool=pool,dataset=r,variant=variant,completed=completed,total=R*4);save_json(status,js)
    fit(variant,301,1000,n=630,tag='_C',cpus=cpus,pool=pool,dataset=r)
   s=json.loads((source/'status.json').read_text())
   if not s['converged'] and s['gradient_relative_to_penalty']<1e-3:certify(source,630,variant,pool=pool,dataset=r);s=json.loads((source/'status.json').read_text())
   if not s['converged']:
    save_json(status,dict(state='blocked_on_unconverged_model',pool=pool,dataset=r,variant=variant,source=str(source),completed=completed,total=R*4));print('C STOP',pool,r,variant,flush=True);return
   t=FullTask(630,pool,r,variant);z=load(source/'predictions.npz');assert str(z['train_hash'])==t.hash
   for sp in ['icl','idg']:assert str(z[sp+'_hash'])==t.ev[sp][3]
   save_json(marker,dict(converged=True,pool=pool,dataset=r,variant=variant,source=str(source),train_hash=t.hash,init_seed=301,lambda_nn=LNN,reused=pool==0 and r==0 and variant in reused));completed+=1;save_json(status,dict(state='running',completed=completed,total=R*4,pool=pool));print('C COMPLETE',pool,r,variant,completed,flush=True)
 save_json(status,dict(state='complete',completed=completed,total=R*4,pool=pool))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pool',type=int,required=True);p.add_argument('--datasets',type=int,default=4);a=p.parse_args();run(a.pool,a.datasets)
