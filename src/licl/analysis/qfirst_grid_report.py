"""Analysis of stored qfirst_grid predictions."""
from pathlib import Path
import sys
_scripts = str(Path(__file__).resolve().parents[3] / "scripts")
if _scripts not in sys.path:
    sys.path.append(_scripts)
from qfirst_grid import GRID, ROOT, OLD, RUN, MODEL, OUT, CFG, ids, reference, read, save_json, np, csv, pool_bootstrap, curve_array

def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=[]
    counts={}
    for n in GRID:
        vals=[]
        counts[n]=0
        for b in range(4):
            preds=[[],[]]
            common=None
            for r in ids(n,b):
                key=f"n{n}_pool{b}_data{r}"
                q=ROOT/"runs"/OLD.get(n,RUN)/MODEL/key/"accepted.json"
                if not q.exists():continue
                a,z=read(q),read(reference(n,b,r)/MODEL/key/"accepted.json")
                assert a["certified"] and z["certified"] and a["train_hash"]==z["train_hash"] and a["eval_hashes"]==z["eval_hashes"]
                for data,rec in zip(preds,(a,z)):
                    with np.load(rec["predictions"]) as p:
                        h=str(p["idg_hash"])
                        assert h==rec["eval_hashes"]["idg"] and common in (None,h)
                        common=h
                        data.append(p["idg"])
                counts[n]+=1
            if len(preds[0])==4:
                vals.append([np.var(y,axis=0,ddof=1).mean() for y in preds])
        if len(vals)==4:
            a=np.array(vals)
            rows.append(dict(tau=n/900,means=a.mean(axis=0).tolist(),ci=[pool_bootstrap(v).tolist() for v in a.T],pools=vals,paired_ci=pool_bootstrap(a[:,0]-a[:,1]).tolist()))
    save_json(OUT/"matched.json",dict(counts=counts,rows=rows))
    dest=ROOT/"results/figures"/RUN
    dest.mkdir(parents=True,exist_ok=True)
    with (ROOT/"results/tables/ell9810_combined/idg_interpolation_latest.csv").open() as f:old=list(csv.DictReader(f))
    for combined,name in [(False,"q_vs_v"),(True,"combined")]:
        fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
        def draw(x,y,lo,hi,label,color):
            ax.errorbar(x,y,yerr=np.array([np.subtract(y,lo),np.subtract(hi,y)]),fmt="o-",ms=4,capsize=2,color=color,label=label)
        if combined:
            for model,label,color in [("reduced_linear_attention","Reduced linear attention","#168246"),("affine_full","Affine full KQV","#226eb0"),("theory_full","Theory-full KQV (original v first)","#bd6013")]:
                pts=sorted([r for r in old if r["model"]==model],key=lambda r:float(r["tau"]))
                draw(*[[float(r[k]) for r in pts] for k in ("tau","E1","CI_low","CI_high")],label,color)
            c=read(CFG);t=np.linspace(.3,1.4,650)
            ax.plot(t,curve_array(t,c["lambda_theory"],c["gamma"],c["kappa"],c["sigma"])["idg_E1"],"k--",lw=1.4,label="Asymptotic theory")
        for j,label,color in [(0,"Theory-full KQV (Q first)","#783e99"),(1,"Theory-full KQV (original v first)","#bd6013")]:
            if combined and j==1:continue
            draw([r["tau"] for r in rows],[r["means"][j] for r in rows],[r["ci"][j][0] for r in rows],[r["ci"][j][1] for r in rows],label,color)
        ax.set(xlabel="Sample complexity  τ",ylabel="IDG fluctuation error  (R − 1 corrected)",title="Original cohorts and Q-first (4 × 4)" if combined else "Matched task pools and datasets (4 × 4)")
        ax.legend();fig.savefig(dest/(name+".png"),dpi=175);plt.close(fig)
    return counts

