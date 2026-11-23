import time,json
from pathlib import Path
from .storage import save_json as save
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))

class Exhausted(Exception):pass

class ActiveBudget:
 def __init__(self,path,cap,seed_used=0):
  self.path=Path(path);self.cap=cap;self.prior=read(path).get('active_seconds_used',seed_used) if self.path.exists() else seed_used
  self.start=time.monotonic();self.last=0.;self.phase_cap=cap;self.phase_start=self.start;self.flush(True)
 def used(self):return self.prior+time.monotonic()-self.start
 def flush(self,force=False):
  now=time.monotonic()
  if force or now-self.last>=10:
   save(self.path,dict(active_seconds_used=self.used(),cap_seconds=self.cap,clock='monotonic; downtime excluded',updated=time.time()));self.last=now
 def check(self):
  self.flush()
  if self.used()>=self.cap or time.monotonic()-self.phase_start>=self.phase_cap:
   self.flush(True);raise Exhausted('active budget reached; checkpoint retained')
 def phase(self,seconds):self.phase_cap=seconds;self.phase_start=time.monotonic()
 def finish(self):self.flush(True)
