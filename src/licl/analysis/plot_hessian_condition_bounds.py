"""Display numerical resolution explicitly for full-coordinate condition numbers."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from ell9810_hessian_condition import OUT, FIG, GRID, np, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    with (OUT/"per_checkpoint.csv").open() as f:rows=list(csv.DictReader(f))
    with (OUT/"jacobian_gram.csv").open() as f:gn=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,2,figsize=(11,7.3),layout="constrained")
    for name,p,col in [("reduced linear attention",930,"#228052"),("Q-first KQV",1953,"#793e9d"),("Affine KQV",2911,"#276ca3")]:
        for ax,kind in zip(axs.flat,["reg","mse","gn","gap"]):
            x=[];v=[];bound=[]
            for n in GRID:
                a=[r for r in (gn if kind in ("gap","gn") else rows) if r["model"]==name and int(round(float(r["tau"])*900))==n]
                x.append(n/900);values=[];flags=[]
                for r in a:
                    if kind in ("gn","gap"):
                        values.append(float(r["condition_active" if kind=="gn" else "positive_edge"]));flags.append(False)
                    else:
                        if kind=="reg":
                            high=float(r["max_abs"]);low=float(r["min_abs"]);tol=float(r["tol"])
                        else:
                            shift=2*2e-5/30 if name=="reduced linear attention" else 1e-6
                            # J^T J dominates the upper end in these runs; use the spectral endpoints.
                            high=max(abs(float(r["min_signed"])-shift),abs(float(r["max_abs"])-shift))
                            low=float(r["data_min_abs"]);tol=p*np.finfo(float).eps*high
                        values.append(high/max(low,tol));flags.append(low<=tol)
                v.append(np.median(values) if a else np.nan);bound.append(any(flags))
            x=np.array(x);v=np.array(v);bound=np.array(bound)
            ax.plot(x,v,color=col,lw=1.35,label=name)
            ax.scatter(x[~bound],v[~bound],s=17,color=col)
            ax.scatter(x[bound],v[bound],s=40,marker="^",edgecolor=col,facecolor="none")
    for ax,y in zip(axs.flat,["Regularized loss Hessian κ₂","Training MSE Hessian κ₂","Gauss–Newton: positive-spectrum ratio","Gauss–Newton: lowest resolved positive eigenvalue"]):
        ax.set_yscale("log");ax.set(xlabel="Sample complexity τ",ylabel=y)
        for t in (.5,1.):ax.axvline(t,lw=.7,color="0.7",ls=":")
    axs[0,0].legend(fontsize=8)
    fig.suptitle("κ = 0.5 · medians across certified checkpoints\nOpen triangles: numerical lower bounds; gaps: no certified sample")
    fig.savefig(FIG/"condition_summary.png",dpi=175)
if __name__=="__main__":main()
