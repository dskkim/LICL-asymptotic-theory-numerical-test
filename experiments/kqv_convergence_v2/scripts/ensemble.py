"""Expand only after all three initialization pilots meet strict convergence."""
from core import *
from gn import gn
import shutil
MAIN=[450,630,900];NINE=[315,405,450,495,630,765,855,900,945]

def main():
 for seed in [301,302,303]:
  p=RUN/f'A_gn_seed{seed}'/'status.json';assert p.exists() and json.loads(p.read_text())['converged'],'Stable Phase A required'
 save_json(RUN/'phase_A_GN_validated.json',dict(three_initializations_converged=True,optimizer='joint-factor Gauss-Newton',supplementary_Adam_LBFGS_may_still_be_running=True))
 for stage,ns in [('three_tau',MAIN),('nine_tau',NINE)]:
  for n in ns:
   for b in range(2):
    for r in range(4):
     jd=RUN/'B'/f'n{n}_pool{b}_data{r}'
     if (jd/'status.json').exists() and json.loads((jd/'status.json').read_text())['converged']:continue
     t=Task(n,b,r)
     if n==630 and b==0 and r==0 and not jd.exists():
      shutil.copytree(RUN/'A_gn_seed301',jd);old=json.loads((jd/'status.json').read_text());assert old['train_hash']==t.hash;save_json(jd/'reuse.json',dict(source='A_gn_seed301',same_dataset_hash=t.hash,same_init_seed=301))
     else:gn(t,301,jd)
     status=json.loads((jd/'status.json').read_text());save_json(RUN/'B_status.json',dict(state='running',stage=stage,current=str(jd.name),last_converged=status['converged']))
     if not status['converged']:save_json(RUN/'B_status.json',dict(state='needs_optimizer_diagnosis',stage=stage,model=jd.name));return
  save_json(RUN/f'B_{stage}_complete.json',dict(models=len(ns)*8,all_converged=True))
 save_json(RUN/'B_status.json',dict(state='complete',models=72,all_converged=True))
if __name__=='__main__':main()