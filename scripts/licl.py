"""Explicit entry point; no implicit sweep or resume."""
from pathlib import Path
import sys,argparse,json,subprocess,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
 sub.add_parser('status');r=sub.add_parser('resume');r.add_argument('--confirm',action='store_true')
 r=sub.add_parser('report');r.add_argument('--include-tau03',action='store_true')
 a=p.parse_args();run=ROOT/'runs/full_kqv_final_v1'
 if a.command=='status':
  for n in ['maintenance_pause.json','affine_full/status.json','tau11_finite_summary.json']:
   q=run/n
   if q.exists():print(n,q.read_text())
 elif a.command=='report':
  return subprocess.call([sys.executable,'-B',str(ROOT/'experiments/full_kqv_final_v1/report.py')]+(['--include-tau03'] if a.include_tau03 else []),cwd=ROOT)
 else:
  if not a.confirm:p.error('Resume starts existing training; pass --confirm only after authorization')
  from licl.runtime.storage import save_json
  from licl.runtime.locking import lock
  with lock(run/'maintenance_resume.lock',False):
   if not (ROOT/'runs/reorganization_20261124/validation_passed.json').exists():raise RuntimeError('Refactor validation must pass first')
   pause=run/'maintenance_pause.json';info=json.loads(pause.read_text())
   if info.get('resumed_at'):raise RuntimeError('Maintenance already resumed; use status')
   import psutil
   for process in psutil.process_iter(['cmdline']):
    args=process.info['cmdline'] or []
    if any('full_kqv_final_v1/worker.py' in x.replace('\\','/') for x in args):raise RuntimeError('Worker already running')
   now=time.time();seconds=now-info['paused_at'];policy=json.loads((run/'tau11_finite_policy.json').read_text());policy['deadline']+=seconds
   save_json(run/'tau11_finite_policy.json',policy);info.update(resumed_at=now,excluded_maintenance_seconds=seconds);save_json(pause,info)
   sentinel=run/'PAUSE_REQUESTED'
   if sentinel.exists():sentinel.rename(run/f'pause_completed_{int(now)}.txt')
   save_json(run/'affine_full/status.json',dict(state='queued',updated=now))
   with (run/'supervisor_after_maintenance.log').open('ab') as o,(run/'supervisor_after_maintenance_error.log').open('ab') as e:
    subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'experiments/full_kqv_final_v1/supervise.py')],cwd=ROOT,stdout=o,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW)
   print('Resumed from checkpoints; active model budgets unchanged. Reactivate hourly app monitoring separately.')
if __name__=='__main__':raise SystemExit(main())
