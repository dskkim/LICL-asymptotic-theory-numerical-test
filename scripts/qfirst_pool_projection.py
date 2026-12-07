"""Q-first paired pool expansion and query-space analysis of effective RLA coefficients."""
from qfirst_grid import GRID, OLD, RUN as ORIGINAL, QFirst, ROOT, MODEL, read, save_json, lock, np, time, reference, ids, pool_bootstrap
from licl.runtime.storage import fingerprint
from licl.training.data.cache import cached_data
from licl.model.reduced_linear_attention import features_from_gram, ridge_cholesky
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import csv
import shutil
import sys

NS = [360,405,450,495,900,945,990,1080]
RUN = "ell9810_qfirst_selected_b6r6_v1"
OUT = ROOT/"runs"/RUN
CFG = ROOT/"configs"/(RUN+".json")
PEAK = ROOT/"runs/ell9810_peak_b6r6_v1"
def old(n):
    return ROOT/"runs"/OLD.get(n,ORIGINAL)
def folder(n,b,r):
    root=old(n) if b<4 and r in ids(n,b) else OUT
    return root/MODEL/f"n{n}_pool{b}_data{r}"
def datafile(n,b,r):
    key=f"n{n}_pool{b}_data{r}.npz"
    for root in [reference(n,b,r),PEAK,ROOT/"runs/ell9810_peak_b5r5_v1",OUT]:
        p=root/"data"/key
        if p.exists():return p
    return OUT/"data"/key
def pool(b,c):
    return np.random.default_rng(c["pool_seed_base"]+b).normal(size=(c["k"],c["d"]))
class Expanded(QFirst):
    def inputs(self,n,b,r):
        p=datafile(n,b,r)
        seed=self.c["dataset_seed_base"]+10000*b+100*n+r
        if not p.exists():cached_data(p,n,seed,pool(b,self.c),self.c)
        z=self.load(p)
        assert int(z["seed"])==seed and len(z["y"])==n
        ev={s:self.load(PEAK/"data"/f"eval_pool{b}_{s}.npz") for s in ("idg","icl")}
        for a in [z,*ev.values()]:assert str(a["hash"])==fingerprint([a[k] for k in ("G","q","y")])
        return z,ev
def fit(task):
    n,b,r=task
    s=Expanded(ROOT,CFG)
    f=folder(n,b,r)
    assert f.parent.parent==OUT
    if (f/"accepted.json").exists():return
    start=time.monotonic();s.prepare(n,b,r)
    budget=f/"budget.json"
    if not budget.exists():save_json(budget,dict(active_seconds_used=time.monotonic()-start))
    while not (f/"accepted.json").exists():
        used=read(budget)["active_seconds_used"];remaining=s.c["recovery_cap_seconds"]-used
        if remaining<5:return
        result=f/"result.json"
        seconds=remaining if result.exists() else min(remaining,s.c["first_pass_seconds"])
        if result.exists():shutil.copy2(result,f/f"prior_{time.time_ns()}.json")
        s.job(MODEL,n,b,r,seconds)
        if read(budget)["active_seconds_used"]<=used:raise RuntimeError("Budget did not advance")

def analyze(n,br):
    from licl.analysis.qfirst_pool_projection_report import analyze as run_analyze
    return run_analyze(n,br)

def plot(br):
    from licl.analysis.qfirst_pool_projection_report import plot as run_plot
    return run_plot(br)

def main():
    c=read(ROOT/"configs"/(ORIGINAL+".json"));c.update(run_id=RUN,B=6,R=6,ns=NS)
    if not CFG.exists():save_json(CFG,c)
    assert read(CFG)==c
    if "--analyze-existing" in sys.argv:
        for n in GRID:analyze(n,4)
        plot(4);return
    with lock(OUT/"worker.lock",False):
        jobs=[(n,b,r) for n,b,r in product(NS,range(6),range(6)) if b>=4 or r>=4]
        assert len(jobs)==160
        failed=[]; analyzed=set();save_json(OUT/"status.json",dict(state="running",remaining=160))
        with ProcessPoolExecutor(max_workers=4) as ex:
            fs={ex.submit(fit,t):t for t in jobs}
            for fu in as_completed(fs):
                task=fs.pop(fu);n=task[0]
                try:fu.result()
                except Exception as err:failed.append([task,repr(err)])
                if n not in analyzed and all((folder(n,b,r)/"accepted.json").exists() for b,r in product(range(6),repeat=2)):
                    analyze(n,6);plot(6);analyzed.add(n)
                save_json(OUT/"status.json",dict(state="running" if fs else ("complete" if len(analyzed)==8 else "needs_review"),remaining=len(fs),complete_n=sorted(analyzed),errors=failed))
if __name__=="__main__":main()
