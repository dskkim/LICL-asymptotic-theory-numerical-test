"""Data, persistence and inference support for the approved full-linear run."""
import os,time,json,hashlib,io
from pathlib import Path
import numpy as np
from licl.training.data.contexts import sample_contexts
from model import compress,decomposition

from licl.runtime.storage import atomic
from licl.runtime.storage import save_json
from licl.runtime.storage import save_npz
from licl.runtime.storage import fingerprint
from licl.training.data.cache import generate
from licl.training.data.cache import cached_data

def stage_jobs(c,stage):
 if stage in [1,2]:return [(n,b,r) for n in c['main_n'] for b in range(c['base_pools']) for r in range(c['base_R'])]
 return [(n,b,r) for n in c['expanded_n'] for b in range(c['expanded_pools']) for r in range(c['expanded_R']) if not(b<c['base_pools'] and r<c['base_R'])]
def indices(c,n,step):
 rng=np.random.default_rng(np.random.SeedSequence([c['batch_seed'],n,step]))
 return np.array([rng.choice(n,n//10,replace=False) for _ in range(1000)],dtype=np.int32)

def uncertainty(pred,y):
 out=decomposition(pred,y);R=len(pred)
 # Delete-one jackknife SE for unbiased dataset variance; contexts are not models.
 vals=np.array([decomposition(np.delete(pred,i,axis=0),y)['E1_unbiased'] for i in range(R)]) if R>=3 else np.array([])
 out['E1_unbiased_dataset_jackknife_se']=float(np.sqrt((R-1)/R*np.sum((vals-vals.mean())**2))) if len(vals) else None
 return out
