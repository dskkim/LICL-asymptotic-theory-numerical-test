"""Bounded recovery authorized 2026-11-15; no sweep or tolerance changes."""
from support import *
import msvcrt, traceback

def main():
 lock=open(RUN/'worker.lock','a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 import support as s
 recovery=RUN/'recovery_20261115';recovery.mkdir(exist_ok=True)
 budget=recovery/'budget.json'
 if not budget.exists():save_json(budget,dict(start=time.time(),deadline=time.time()+3600,seconds=3600,reason='User authorized continuing interrupted computation; bounded single-model diagnostic'))
 s.LIMIT=float(json.loads(budget.read_text())['deadline']);s.JOB_LIMIT=s.LIMIT
 checktime()
 jd=RUN/'jobs/n945_pool0_data0_seed301';out=jd/'projected_full_n945_seed301'
 backup=recovery/'before_projected'
 if not backup.exists():shutil.copytree(out,backup)
 for name in ['failed.json','inputs.json']:
  if (jd/name).exists() and not (recovery/name).exists():shutil.copy2(jd/name,recovery/name)
 save_json(recovery/'status.json',dict(state='running',pid=os.getpid(),deadline=s.LIMIT,from_iteration=int(load(out/'latest.npz')['iteration']),maximum_iteration=500))
 pn.NEW=jd;pn.FullTask=lambda n,b,r,variant:Task(n,0,0,variant);pn.Conditional=Conditional
 try:
  pn.fit('full',301,n=945,maxiter=500,cpus=tuple(CFG['cpus']))
  status=json.loads((out/'status.json').read_text())
  if not status['converged']:cs.certify(out,945,'full',301,0,0)
  status=json.loads((out/'status.json').read_text())
  if status['converged']:validate_endpoint(out,Task(945,0,0,'full'))
  save_json(recovery/'status.json',dict(state='converged' if status['converged'] else 'not_converged',solver=status,deadline=s.LIMIT,note='Main queue not restarted; original failure record retained for provenance'))
 except Deadline:
  save_json(recovery/'status.json',dict(state='time_limit',deadline=s.LIMIT,note='Latest solver checkpoint preserved; no tolerance changes'))
 except Exception:
  save_json(recovery/'status.json',dict(state='failed',traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
