"""Local bounded recovery supervisor; no scheduled task or automatic model acceptance."""
import sys,time,json,subprocess,msvcrt,traceback
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/theory_full_kqv_match_existing_v2'
SCRIPT='experiments/theory_full_kqv_control/match_existing.py'
def save(d):
 p=RUN/'supervisor_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def alive():
 for p in psutil.process_iter(['cmdline']):
  args=p.info['cmdline'] or []
  if any(a.replace('\\','/').endswith(SCRIPT) for a in args):return True
 return False
if __name__=='__main__':
 lock=open(RUN/'supervisor.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 restarts=[]
 while True:
  try:
   st=json.loads((RUN/'status.json').read_text())
   if (RUN/'PAUSE_REQUESTED').exists() or st.get('state') in ['paused_by_user','complete','needs_diagnosis']:
    save(dict(state='stopped',reason=st.get('state'),updated=time.time()));break
   if not alive():
    restarts=[t for t in restarts if time.time()-t<600]
    if len(restarts)>=3:
     save(dict(state='needs_diagnosis',reason='three restarts within ten minutes; preserve checkpoints, no blind loop',updated=time.time()));break
    stamp=time.strftime('%Y%m%d_%H%M%S');out=open(RUN/f'worker_auto_{stamp}.log','ab');err=open(RUN/f'error_auto_{stamp}.log','ab')
    p=subprocess.Popen([str(ROOT/'.venv/Scripts/python.exe'),'-B','-u',SCRIPT],cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
    out.close();err.close();restarts.append(time.time());save(dict(state='restarted',launcher_pid=p.pid,updated=time.time(),restarts_in_ten_minutes=len(restarts)))
   else:save(dict(state='watching',updated=time.time()))
  except Exception:save(dict(state='check_error',traceback=traceback.format_exc(),updated=time.time()))
  time.sleep(30)
