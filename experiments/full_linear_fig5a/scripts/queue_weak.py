"""Sequential approved experiment queue; never competes with the baseline."""
import json,time,subprocess,sys,os
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/full_linear_weak_queue_v1';RUN.mkdir(parents=True,exist_ok=True)
def status(state,**kw):
 p=RUN/'status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(state=state,utc=datetime.now(timezone.utc).isoformat(),**kw)));os.replace(t,p)
def main():
 lock=(RUN/'worker.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0)
 import msvcrt
 msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 base=ROOT/'runs/full_linear_fig5a_main_v1'
 stop=json.loads((base/'deadline.json').read_text())['stop']
 while True:
  if time.time()>=stop:status('time_limit');return
  try:s=json.loads((base/'status.json').read_text())
  except (OSError,ValueError):time.sleep(30);continue
  if s['state']=='complete':break
  if s['state'] in ['failed','time_limit']:status('blocked_baseline',baseline=s);return
  status('waiting_baseline',baseline_stage=s.get('stage'));time.sleep(30)
 # Conservative measured-rate estimates with overhead; never extend original deadline.
 for phase,required_hours in [(1,3.7),(2,14.7)]:
  if (stop-time.time())/3600<required_hours:status('insufficient_budget',phase=phase,remaining_hours=(stop-time.time())/3600);return
  for arm in ['no_decay','l2_1e6']:
   status('running',phase=phase,arm=arm)
   rd=ROOT/'runs'/('full_linear_weak_'+arm+'_v1');rd.mkdir(exist_ok=True)
   with (rd/'worker.log').open('a') as out,(rd/'error.log').open('a') as err:
    subprocess.run([sys.executable,'-B','-u',str(EXP/'scripts/run_weak.py'),'--arm',arm,'--phase',str(phase)],cwd=ROOT,stdout=out,stderr=err,check=True)
   rs=json.loads((rd/'status.json').read_text())
   if rs['state'] not in ['phase1_complete','complete']:status('stopped_arm',arm=arm,detail=rs);return
  subprocess.run([sys.executable,'-B',str(EXP/'scripts/compare_weak.py')],cwd=ROOT,check=True)
  status('phase_complete',phase=phase)
 status('complete')
if __name__=='__main__':
 try:main()
 except Exception as e:status('failed',error=repr(e));raise
