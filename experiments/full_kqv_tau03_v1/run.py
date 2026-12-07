"""Tau .3 extension using original final-study solvers and immutable shared data."""
import os,sys,time,json,traceback,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/full_kqv_final_v1'))
import worker as w
from common import *
import psutil
ORIGINAL=RUN;EXT=ROOT/'runs/full_kqv_tau03_v1';w.RUN=EXT
s.CFG=dict(s.CFG,cpus=[6,7])
MODELS=['reduced_linear_attention','theory_full','affine_full']
def status(state,**kw):save(EXT/'status.json',dict(state=state,pid=os.getpid(),updated=time.time(),counts={m:len(list((EXT/m).glob('n*/accepted.json'))) for m in MODELS},target_per_model=64,**kw))
oldcheck=s.checktime
def check():
 if (ORIGINAL/'PAUSE_REQUESTED').exists():raise s.Deadline('original user pause')
 oldcheck()
s.checktime=check

def report():
 subprocess.run([sys.executable,'-B',str(ROOT/'experiments/full_kqv_final_v1/report.py'),'--include-tau03'],cwd=ROOT,check=True)

def main():
 psutil.Process().cpu_affinity([6,7]);psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 assert read(ORIGINAL/'theory_full/status.json')['state']=='complete'
 with lock(EXT/'worker.lock',False):
  for recovery in [False,True]:
   for b in range(8):
    for r in range(8):
     n=270
     for m in MODELS:
      if recovery and m=='reduced_linear_attention':continue
      w.MODEL=m;w.BUDGET=None;s.LIMIT=s.JOB_LIMIT=float('inf');out=w.output(n,b,r);out.mkdir(parents=True,exist_ok=True)
      if (EXT/'PAUSE_REQUESTED').exists() or (ORIGINAL/'PAUSE_REQUESTED').exists():status('paused_by_user');return
      if (out/'accepted.json').exists() or w.reuse(n,b,r):continue
      marker='recovery_finished.json' if recovery else 'first_pass.json'
      if (out/marker).exists():continue
      status('running',model=m,job=key(n,b,r),phase='recovery' if recovery else 'first_pass')
      if m=='reduced_linear_attention':
       try:
        jd=w.canonical(n,b,r);jd.mkdir(parents=True,exist_ok=True);s.ridge(s.Task(n,b,r,'full'),jd);w.reuse(n,b,r)
       except Exception:save(out/'failure.json',dict(traceback=traceback.format_exc(),updated=time.time()))
       continue
      w.BUDGET=ActiveBudget(out/'budget.json',14400);w.BUDGET.phase(max(0,(14400 if recovery else 1800)-w.BUDGET.prior));ok=False
      try:ok=w.theory(n,b,r,recovery) if m=='theory_full' else w.affine(n,b,r,recovery)
      except (Exhausted,s.Deadline):save(out/'last_stop.json',dict(used=w.BUDGET.used(),reason='bounded phase or user pause'))
      except Exception:save(out/'failure.json',dict(traceback=traceback.format_exc(),updated=time.time()))
      finally:w.BUDGET.finish();w.BUDGET=None;s.JOB_LIMIT=float('inf')
      if (EXT/'PAUSE_REQUESTED').exists() or (ORIGINAL/'PAUSE_REQUESTED').exists():status('paused_by_user');return
      save(out/marker,dict(certified=bool(ok),updated=time.time()))
     if r in [3,7]:report()
  status('complete' if all(len(list((EXT/m).glob('n*/accepted.json')))==64 for m in MODELS) else 'needs_diagnosis');report()
if __name__=='__main__':
 try:main()
 except Exception:
  save(EXT/'fatal_error.json',dict(traceback=traceback.format_exc(),updated=time.time()));raise
