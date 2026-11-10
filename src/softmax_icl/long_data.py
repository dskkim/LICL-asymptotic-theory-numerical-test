"""Chunked fixed-data generation; explicit v1 seed scheme and chunk=32.
Same Gaussian distribution as data.py, different deterministic RNG draw schedule.
"""
import numpy as np
from .data import make_task_pool, sample_contexts, Contexts, array_hash

def chunked(n,ell,d,sigma,seed,pool,distribution,chunk=32):
    tokens=np.empty((n,ell+1,d+1),dtype=np.float32)
    targets=np.empty(n,dtype=np.float32)
    tasks=np.empty((n,d),dtype=np.float64)
    ids=np.empty(n,dtype=np.int64)
    seeds=np.random.SeedSequence(seed).spawn((n+chunk-1)//chunk)
    for index,start in enumerate(range(0,n,chunk)):
        end=min(start+chunk,n)
        s=int(seeds[index].generate_state(1)[0])
        part=sample_contexts(n=end-start,ell=ell,d=d,sigma=sigma,seed=s,pool=pool,distribution=distribution)
        tokens[start:end]=part.tokens;targets[start:end]=part.targets
        tasks[start:end]=part.tasks;ids[start:end]=part.task_indices
    return Contexts(tokens,targets,tasks,ids,distribution,None if pool is None else array_hash(pool))

def make_splits(c):
    pool=make_task_pool(c.d,c.k,c.seeds.pool)
    splits={}
    for name,n,seed in (("train",c.n,c.seeds.dataset),("validation",c.eval_contexts,c.seeds.validation),("icl",c.eval_contexts,c.seeds.icl),("idg",c.eval_contexts,c.seeds.idg)):
        splits[name]=chunked(n,c.ell,c.d,c.sigma,seed,None if name=="icl" else pool,name)
    return pool,splits
