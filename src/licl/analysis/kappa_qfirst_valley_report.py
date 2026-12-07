"""Analysis of stored kappa_qfirst_valley predictions."""
from pathlib import Path
import sys
_scripts = str(Path(__file__).resolve().parents[3] / "scripts")
if _scripts not in sys.path:
    sys.path.append(_scripts)
from kappa_qfirst_valley import Sweep, ROOT, cfg, NS, MODEL, OUT, read, save_json, np, pool_bootstrap

def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(layout="constrained");stats={}
    for k in (9,21):
        s=Sweep(ROOT,cfg(k));stats[k]={}
        xs=[];ys=[];ci=[]
        for n in NS:
            a=[]
            for b in range(4):
                preds=[];h=None
                for r in range(4):
                    f=s.run/MODEL/s.key(n,b,r)/"accepted.json"
                    if not f.exists():continue
                    rec=read(f)
                    with np.load(rec["predictions"]) as z:
                        assert rec["certified"] and str(z["idg_hash"])==rec["eval_hashes"]["idg"] and h in (None,str(z["idg_hash"]))
                        h=str(z["idg_hash"]);preds.append(z["idg"])
                if len(preds)==4:a.append([b,np.var(preds,axis=0,ddof=1).mean()])
            stats[k][n]=a
            if len(a)==4:
                vals=np.array(a)[:,1];xs.append(n/900);ys.append(vals.mean());ci.append(pool_bootstrap(vals))
        if xs:
            lo,hi=np.array(ci).T;ax.errorbar(xs,ys,yerr=[ys-lo,hi-ys],fmt="o-",capsize=3,label=f"κ={k/30:.1f}")
    tables = ROOT / "results" / "tables" / OUT.name
    figures = ROOT / "results" / "figures" / OUT.name
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    save_json(tables/"per_pool.json",stats)
    if ax.lines:
        ax.legend();ax.set(xlabel="τ",ylabel="IDG E₁")
        fig.savefig(figures/"kappa_comparison.png",dpi=175)
    plt.close(fig)
