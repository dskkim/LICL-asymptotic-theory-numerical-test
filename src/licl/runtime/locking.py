from pathlib import Path
from contextlib import contextmanager
import time,msvcrt

@contextmanager
def lock(p,wait=True):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);f=open(p,'a+b');f.seek(0);f.write(b'0');f.flush()
 while True:
  try:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);break
  except OSError:
   if not wait:f.close();raise
   time.sleep(.2)
 try:yield
 finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1);f.close()
