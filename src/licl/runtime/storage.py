import os,time,json,hashlib,io
from pathlib import Path
import numpy as np

def atomic(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_bytes(data)
 for attempt in range(100):
  try:os.replace(temp,path);return
  except PermissionError:
   if attempt==99:raise
   time.sleep(.05)

def save_json(path,obj):atomic(path,json.dumps(obj,indent=2).encode())

def save_npz(path,**arrays):
 buf=io.BytesIO();np.savez(buf,**arrays);atomic(path,buf.getvalue())

def fingerprint(arrays):
 h=hashlib.sha256()
 for a in arrays:
  a=np.ascontiguousarray(a);h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
 return h.hexdigest()
