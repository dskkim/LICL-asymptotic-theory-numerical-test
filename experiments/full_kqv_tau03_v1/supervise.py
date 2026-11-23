"""Restart unexpected extension exits only, bounded to three per ten minutes."""
import sys,time,json,subprocess,msvcrt
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/full_kqv_tau03_v1';RUN.mkdir(exist_ok=True)
f=open(RUN/'supervisor.lock','a+b');f.seek(0);f.write(b'0');f.flush();f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
attempts=[]
while True:
 p=RUN/'status.json';state=json.loads(p.read_text()).get('state') if p.exists() else None
 if state in ['complete','needs_diagnosis','paused_by_user'] or (RUN/'PAUSE_REQUESTED').exists() or (ROOT/'runs/full_kqv_final_v1/PAUSE_REQUESTED').exists():break
 attempts=[x for x in attempts if time.time()-x<600]
 if len(attempts)>=3:
  (RUN/'supervisor_failure.json').write_text(json.dumps({'reason':'three exits in ten minutes','updated':time.time()}));break
 stamp=time.strftime('%Y%m%d_%H%M%S');attempts.append(time.time())
 with (RUN/('worker_'+stamp+'.log')).open('ab') as out,(RUN/('error_'+stamp+'.log')).open('ab') as err:
  proc=subprocess.Popen([str(ROOT/'.venv/Scripts/python.exe'),'-B','-u',str(Path(__file__).parent/'run.py')],cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
  proc.wait()
 time.sleep(5)
