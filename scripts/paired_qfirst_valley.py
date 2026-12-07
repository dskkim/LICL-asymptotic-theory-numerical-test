"""Compare IDG fluctuations on identical pools around the interpolation threshold."""
from paired_qfirst_tau105 import BASE, Q_FIRST, QFirst, InitializedStudy, ROOT, MODEL, read, save_json, lock, np, time
from train_reduced_init import reference
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import os

RUN = "ell9810_qfirst_valley"
OUT = ROOT/"runs"/RUN
POINTS = (900,945,990)
METHODS = ("Joint first","Q first")
def study(method):
    name = RUN if method else BASE
    return (QFirst if method else InitializedStudy)(ROOT,ROOT/"configs"/(name+".json"))

def fit(task):
    b,r,n,m = task
    s=study(m)
    folder=s.run/MODEL/s.key(n,b,r)
    if (folder/"accepted.json").exists():
        return
    started=time.monotonic()
    s.prepare(n,b,r)
    budget=folder/"budget.json"
    if not budget.exists():
        save_json(budget,dict(active_seconds_used=time.monotonic()-started))
    for phase in ("first_pass","recovery_done"):
        marker=folder/(phase+".json")
        if marker.exists():
            continue
        remain=s.c["recovery_cap_seconds"]-read(budget)["active_seconds_used"]
        if remain<=1:
            break
        seconds=min(remain,s.c["first_pass_seconds"]) if phase=="first_pass" else remain
        result=s.job(MODEL,n,b,r,seconds)
        save_json(marker,dict(certified=result["certified"]))
        if result["certified"]:
            break

def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,4.6),sharey=True,layout="constrained")
    records=[]
    for m,ax in enumerate(axes):
        grid=np.full((4,3),np.nan)
        counts=[]
        intervals=[]
        for j,n in enumerate(POINTS):
            run=(Q_FIRST if n==945 else RUN) if m else BASE
            count=0
            for b in range(4):
                preds=[]
                ref=reference(945,b,0)
                with np.load(ref/"data"/f"eval_pool{b}_idg.npz") as z:
                    common=str(z["hash"])
                for r in range(4):
                    key=f"n{n}_pool{b}_data{r}"
                    cert=ROOT/"runs"/run/MODEL/key/"accepted.json"
                    if not cert.exists():
                        continue
                    a=read(cert)
                    old=read(reference(n,b,r)/MODEL/key/"accepted.json")
                    assert a["train_hash"]==old["train_hash"] and a["eval_hashes"]["idg"]==common
                    assert a["certified"] and len(a["checks"])==2
                    with np.load(a["predictions"]) as z:
                        assert str(z["idg_hash"])==common
                        preds.append(z["idg"])
                    count+=1
                if len(preds)==4:
                    grid[b,j]=np.var(preds,axis=0,ddof=1).mean()
            counts.append(count)
        for b,row in enumerate(grid):
            ax.plot(np.array(POINTS)/900,row,"o-",label=f"Pool {b}")
        both=np.isfinite(grid).all(axis=1)
        diff=grid[both][:,[0,2]]-grid[both][:,[1]]
        if both.sum()==4:
            means=diff[np.array(list(product(range(4),repeat=4)))].mean(axis=1)
            intervals=np.quantile(means,[.025,.975],axis=0).T.tolist()
        records.append(dict(method=METHODS[m],certified=counts,pool_E1=[[float(x) if np.isfinite(x) else None for x in row] for row in grid],matched_pools=np.where(both)[0].tolist(),left_right_minus_center=diff.tolist(),paired_bootstrap95=intervals))
        ax.set(title=METHODS[m],xticks=np.array(POINTS)/900,xlim=(.99,1.11),xlabel="Sample complexity  τ")
    axes[0].set_ylabel("IDG fluctuation error  (R − 1 corrected)")
    axes[1].legend()
    fig.suptitle("Matched task pools · four datasets per plotted point")
    dest=ROOT/"results/figures"/RUN
    dest.mkdir(exist_ok=True,parents=True)
    tmp=dest/"paired.tmp.png"
    fig.savefig(tmp,dpi=170)
    tmp.replace(dest/"paired.png")
    plt.close(fig)
    save_json(OUT/"paired.json",records)

def main():
    cfg=read(ROOT/"configs"/(Q_FIRST+".json"))
    cfg.update(run_id=RUN,ns=[900,990])
    path=ROOT/"configs"/(RUN+".json")
    if not path.exists():save_json(path,cfg)
    assert read(path)==cfg
    OUT.mkdir(exist_ok=True)
    with lock(OUT/"worker.lock",False),lock(ROOT/"runs"/BASE/"worker.lock",False):
        report()
        jobs=list(product(range(4),range(4),(900,990),range(2)))
        failures=[]
        with ProcessPoolExecutor(max_workers=4) as pool:
            pending={pool.submit(fit,t):t for t in jobs}
            for result in as_completed(pending):
                task=pending.pop(result)
                try:result.result()
                except Exception as exc:failures.append(dict(task=task,error=repr(exc)))
                report()
                save_json(OUT/"status.json",dict(remaining=len(pending),failures=failures,pid=os.getpid()))
if __name__=="__main__":main()
