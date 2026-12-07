"""Rebuild the IDG figure from pool-level measurements without training."""
from pathlib import Path
import csv
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dest = Path(__file__).resolve().parents[1] / "results" / "task_diversity"
with (dest / "complete.csv").open(encoding="utf-8-sig", newline="") as f:
    records = list(csv.DictReader(f))
if len(records) != 50:
    raise ValueError("Expected 50 pool-level observations")
fig,ax=plt.subplots(figsize=(8.6,5.1),layout="constrained")
rows=[]
for k,color,marker in [(9,"#1674b0","o"),(15,"#ac4c12","s"),(21,"#14765c","^")]:
    ns=[900,945,990] if k==15 else [900,945,990,1035]
    R=6 if k==15 else 4
    pools = list(range(R))
    subset = [r for r in records if float(r["kappa"]) == k/30 and int(r["R"]) == R]
    lookup = {(int(r["pool"]), float(r["tau"])): r for r in subset}
    values = [[float(lookup[b,n/900]["E1_pool"]) for n in ns] for b in pools]
    x=np.array(ns)/900
    data=np.array(values);B=len(data)
    assert B>=3
    idx=np.array(list(itertools.product(range(B),repeat=B)))
    lo,hi=np.quantile(data[idx].mean(1),[.025,.975],axis=0)
    mean=data.mean(0)
    for b in pools:
        for key, actual in [("ci_low", lo), ("ci_high", hi)]:
            np.testing.assert_allclose(actual, [float(lookup[b,t][key]) for t in x], atol=1e-12, rtol=0)
    rows.extend(zip([k/30]*len(x),x,mean,lo,hi))
    ax.errorbar(x,mean,yerr=[mean-lo,hi-mean],fmt=marker+"-",lw=2,capsize=5,color=color,label=f"κ = {k/30:.1f}    B = {B}, R = {R}")
ax.set_xticks([1,1.05,1.1,1.15],["1.00","1.05","1.10","1.15"])
ax.set(xlabel="Sample complexity τ",ylabel="IDG E₁  (unbiased)",title="Theory-full KQV · Q-first   |   95% pool bootstrap intervals")
ax.grid(alpha=.18);ax.legend();ax.spines[["top","right"]].set_visible(False)
with (dest/"reproduced.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["kappa","tau","mean_E1","ci_low","ci_high"])
    writer.writerows(rows)
fig.savefig(dest/"reproduced.png", dpi=170)
plt.close(fig)
print("Verified 11 intervals and saved", dest/"reproduced.png")
