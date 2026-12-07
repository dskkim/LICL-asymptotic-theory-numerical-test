"""Bounded local recovery of final workers; pause sentinel always takes precedence."""
import os,sys,time,json,subprocess,msvcrt,traceback
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[2];EXP=Path(__file__).parent;RUN=ROOT/'runs/full_kqv_final_v1'
def save(d):
 p=RUN/'supervisor_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def alive(model):
 for p in psutil.process_iter(['cmdline']):
  a=p.info['cmdline'] or []
  if any(x.replace('\\','/').endswith('full_kqv_final_v1/worker.py') for x in a) and model in a:return True
 return False
if __name__=='__main__':
 RUN.mkdir(parents=True,exist_ok=True);f=open(RUN/'supervisor.lock','a+b');f.seek(0);f.write(b'0');f.flush();f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
 restarts={m:[] for m in ['affine_full','theory_full','reduced_linear_attention']};blocked=set()
 while True:
  if (RUN/'PAUSE_REQUESTED').exists():save(dict(state='paused_by_user',updated=time.time()));break
  terminal=[]
  for m in restarts:
   p=RUN/m/'status.json';st=json.loads(p.read_text()) if p.exists() else {}
   if st.get('state') in ['complete','finite_budget_complete','needs_diagnosis','paused_by_user'] or m in blocked:terminal.append(m);continue
   if alive(m):continue
   restarts[m]=[t for t in restarts[m] if time.time()-t<600]
   if len(restarts[m])>=3:blocked.add(m);continue
   d=RUN/m;d.mkdir(parents=True,exist_ok=True);stamp=time.strftime('%Y%m%d_%H%M%S')
   with open(d/f'worker_{stamp}.log','ab') as out,open(d/f'error_{stamp}.log','ab') as err:
    subprocess.Popen([str(ROOT/'.venv/Scripts/python.exe'),'-B','-u',str(EXP/'worker.py'),'--model',m],cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
   restarts[m].append(time.time())
  save(dict(state='finished' if len(terminal)==3 else 'watching',terminal=terminal,blocked=list(blocked),updated=time.time()))
  if len(terminal)==3:break
  time.sleep(30)
