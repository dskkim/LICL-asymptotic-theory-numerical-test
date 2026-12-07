"""Matched Q-first study across task diversities. Each worker owns a whole pool."""
from qfirst_grid import QFirst,ROOT,MODEL,read,save_json,lock,np,time,pool_bootstrap
from licl.training.data.cache import cached_data
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
import shutil
NS=(900,945,990,1035)
OUT=ROOT/"runs/kappa_qfirst_valley_v1"
def cfg(k):return ROOT/"configs"/f"ell9810_qfirst_k{k}_valley.json"
class Sweep(QFirst):
    def inputs(self,n,b,r):
        c=self.c;pool=np.random.default_rng(c["pool_seed_base"]+b).normal(size=(c["k"],c["d"]))
        sets={}
        for key,seed,size,tasks in [(self.key(n,b,r),c["dataset_seed_base"]+10000*b+100*n+r,n,pool),(f"eval_pool{b}_idg",c["idg_seed_base"]+b,c["evaluation_M"],pool),(f"eval_pool{b}_icl",c["icl_seed_base"]+b,c["evaluation_M"],None)]:
            p=self.run/"data"/(key+".npz")
            cached_data(p,size,seed,tasks,c)
            sets[key]=self.load(p)
        return sets[self.key(n,b,r)],{s:sets[f"eval_pool{b}_{s}"] for s in ("idg","icl")}
def work(args):
    k,b=args;s=Sweep(ROOT,cfg(k))
    for r,n in product(range(4),NS):
        f=s.run/MODEL/s.key(n,b,r)
        if (f/"accepted.json").exists():continue
        t=time.monotonic();s.prepare(n,b,r);budget=f/"budget.json"
        if not budget.exists():save_json(budget,dict(active_seconds_used=time.monotonic()-t))
        while not (f/"accepted.json").exists():
            used=read(budget)["active_seconds_used"];left=s.c["recovery_cap_seconds"]-used
            if left<5:break
            result=f/"result.json"
            if result.exists():shutil.copy2(result,f/f"prior_{time.time_ns()}.json")
            s.job(MODEL,n,b,r,left if result.exists() else min(left,s.c["first_pass_seconds"]))
            if read(budget)["active_seconds_used"]<=used:raise RuntimeError("No budget progress")
        save_json(s.run/f"progress_pool{b}.json",dict(n=n,r=r,accepted=(f/"accepted.json").exists(),updated=time.time()))
def report():
    from licl.analysis.kappa_qfirst_valley_report import report as run_report
    return run_report()

def main():
    with lock(OUT/"worker.lock",False):
        for k in (9,21):
            c=read(ROOT/"configs/ell9810_qfirst_grid_v1.json");c.update(run_id=cfg(k).stem,k=k,kappa=k/30,ns=list(NS),B=4,R=4)
            if not cfg(k).exists():save_json(cfg(k),c)
            assert read(cfg(k))==c
        failures=[]
        with ProcessPoolExecutor(max_workers=3) as ex:
            tasks={ex.submit(work,(k,b)):(k,b) for b,k in product(range(4),(9,21))}
            for f in as_completed(tasks):
                try:f.result()
                except Exception as e:failures.append([tasks[f],repr(e)])
                report();save_json(OUT/"status.json",dict(errors=failures,updated=time.time()))
if __name__=="__main__":main()
