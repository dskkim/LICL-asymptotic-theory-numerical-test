"""Finish outstanding paired certificates within the original active-time cap."""
from paired_qfirst_valley import OUT, BASE, ROOT, MODEL, POINTS, read, save_json, lock, time, study, report
import shutil

def main():
    while read(OUT/"status.json")["remaining"]:
        time.sleep(30)
    with lock(OUT/"worker.lock"),lock(ROOT/"runs"/BASE/"worker.lock"):
        for b in range(4):
            for r in range(4):
                for n in (900,990):
                    for m in range(2):
                        s=study(m)
                        folder=s.run/MODEL/s.key(n,b,r)
                        while not (folder/"accepted.json").exists():
                            budget=folder/"budget.json"
                            prior=read(budget)["active_seconds_used"]
                            remaining=s.c["recovery_cap_seconds"]-prior
                            if remaining<5:break
                            if (folder/"result.json").exists():
                                shutil.copy2(folder/"result.json",folder/f"result_before_recheck_{time.time_ns()}.json")
                            save_json(OUT/"recheck_status.json",dict(state="running",job=folder.name,method=m))
                            s.job(MODEL,n,b,r,remaining)
                            if read(budget)["active_seconds_used"]<=prior:raise RuntimeError("No budget progress")
                        report()
        save_json(OUT/"recheck_status.json",dict(state="finished"))
if __name__=="__main__":main()