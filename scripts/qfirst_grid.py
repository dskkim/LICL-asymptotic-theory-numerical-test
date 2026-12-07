"""Complete the matched Q-first grid and generate both requested IDG plots."""
from paired_qfirst_tau105 import QFirst, Q_FIRST, ROOT, MODEL, np, read, save_json, lock, time
from train_reduced_init import reference, ids
from licl.analysis.evaluation.ensemble import pool_bootstrap
from licl.analysis.theory.vectorized import curve_array
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import csv
import shutil

RUN="ell9810_qfirst_grid_v1"
OUT=ROOT/"runs"/RUN
CFG=ROOT/"configs"/(RUN+".json")
GRID=read(ROOT/"configs/ell9810_reduced_init_b4r4_v1.json")["ns"]
OLD={900:"ell9810_qfirst_valley",945:Q_FIRST,990:"ell9810_qfirst_valley"}

def fit(task):
    n,b,r=task
    st=QFirst(ROOT,CFG)
    folder=st.run/MODEL/st.key(n,b,r)
    if (folder/"accepted.json").exists():return
    start=time.monotonic()
    st.prepare(n,b,r)
    budget=folder/"budget.json"
    if not budget.exists():save_json(budget,dict(active_seconds_used=time.monotonic()-start))
    while not (folder/"accepted.json").exists():
        prior=read(budget)["active_seconds_used"]
        left=st.c["recovery_cap_seconds"]-prior
        if left<5:return
        result=folder/"result.json"
        if result.exists():
            shutil.copy2(result,folder/f"before_retry_{time.time_ns()}.json")
        seconds=left if result.exists() else min(left,st.c["first_pass_seconds"])
        st.job(MODEL,n,b,r,seconds)
        if read(budget)["active_seconds_used"]<=prior:raise RuntimeError("Budget did not advance")

def report():
    from licl.analysis.qfirst_grid_report import report as run_report
    return run_report()

def main():
    cfg=read(ROOT/"configs"/(Q_FIRST+".json"));cfg.update(run_id=RUN,ns=[n for n in GRID if n not in OLD])
    if not CFG.exists():save_json(CFG,cfg)
    assert read(CFG)==cfg
    with lock(OUT/"worker.lock",False):
        counts=report()
        failures=[]
        jobs=[(n,b,r) for n in cfg["ns"] for b in range(4) for r in ids(n,b)]
        with ProcessPoolExecutor(max_workers=4) as pool:
            pending={pool.submit(fit,t):t for t in jobs}
            done=0
            for f in as_completed(pending):
                n,b,r=pending.pop(f)
                try:f.result()
                except Exception as exc:failures.append([n,b,r,repr(exc)])
                done+=1
                if done%8==0 or not pending:counts=report()
                save_json(OUT/"status.json",dict(remaining=len(pending),finished=done,failures=failures))
        print("certified",counts,flush=True)
if __name__=="__main__":main()
