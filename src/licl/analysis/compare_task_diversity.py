from pathlib import Path
import csv,json,itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
dest = Path(__file__).resolve().parents[3]/"results"/"task_diversity"
dest.mkdir(parents=True,exist_ok=True)
runs=Path(__file__).resolve().parents[3]/"runs"
def read(p):
    return json.loads(p.read_text())
fig,ax=plt.subplots(figsize=(8.6,5.1),layout="constrained")
rows=[]
for k,color,marker in [(9,"#1674b0","o"),(15,"#ac4c12","s"),(21,"#14765c","^")]:
    ns=[900,945,990] if k==15 else [900,945,990,1035]
    R=6 if k==15 else 4
    pools=[];values=[]
    for b in range(R):
        vec=[]
        for n in ns:
            if k==15:
                a=read(runs/"ell9810_qfirst_selected_b6r6_v1"/"analysis"/f"b6r6_n{n}.json")
                rec=next(x for x in a["pools"] if x["pool"]==b)
                val=rec["E1"]
                assert np.isclose(val,np.array(rec["cov"]).sum())
            else:
                preds=[];h=None
                for r in range(R):
                    path=runs/f"ell9810_qfirst_k{k}_valley"/"theory_full"/f"n{n}_pool{b}_data{r}"/"accepted.json"
                    if not path.exists():break
                    a=read(path)
                    with np.load(a["predictions"]) as z:
                        assert a["certified"] and str(z["idg_hash"])==a["eval_hashes"]["idg"] and h in (None,str(z["idg_hash"]))
                        h=str(z["idg_hash"]);preds.append(z["idg"].astype(float))
                if len(preds)!=R:break
                val=np.var(preds,axis=0,ddof=1).mean()
            vec.append(val)
        if len(vec)==len(ns):
            pools.append(b);values.append(vec)
    x=np.array(ns)/900
    data=np.array(values);B=len(data)
    assert B>=3
    idx=np.array(list(itertools.product(range(B),repeat=B)))
    lo,hi=np.quantile(data[idx].mean(1),[.025,.975],axis=0)
    mean=data.mean(0)
    print(k,pools,mean,lo,hi)
    for b,v in zip(pools,data):
        rows.extend((k/30,t,b,R,e,l,u) for t,e,l,u in zip(x,v,lo,hi))
    ax.errorbar(x,mean,yerr=[mean-lo,hi-mean],fmt=marker+"-",lw=2,capsize=5,color=color,label=f"κ = {k/30:.1f}    B = {B}, R = {R}")
ax.set_xticks([1,1.05,1.1,1.15],["1.00","1.05","1.10","1.15"])
ax.set(xlabel="Sample complexity τ",ylabel="IDG E₁  (unbiased)",title="Theory-full KQV · Q-first   |   95% pool bootstrap intervals")
ax.grid(alpha=.18);ax.legend();ax.spines[["top","right"]].set_visible(False)
tag="complete" if sum(row[0]==.3 for row in rows)==16 else "interim"
with (dest/f"{tag}.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["kappa","tau","pool","R","E1_pool","ci_low","ci_high"]);w.writerows(rows)
fig.savefig(dest/f"{tag}.png",dpi=170)
fig.savefig(dest/"latest.png",dpi=170)
