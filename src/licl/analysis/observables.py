"""Publication plots for susceptibility and task diversity."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from licl.analysis.theory.vectorized import curve_array

def main():
    root=Path(__file__).resolve().parents[3]
    out=root/"results/figures"
    with (root/"data/susceptibility_intervals.csv").open() as f:
        rows=list(csv.DictReader(f))
    x=np.linspace(.3,1.4,2601)
    theory=curve_array(x,2e-5,1/300,.5,.3)
    fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
    ax.plot(x,(1+theory["idg_E1"]/theory["idg_E0"])/x,"k--",label="Asymptotic theory")
    from licl.analysis.idg import STYLES
    for model,(label,color,marker) in STYLES.items():
        pts=sorted((r for r in rows if r["model"]==model),key=lambda r:float(r["tau"]))
        tau,y,lo,hi,pools=np.array([[float(r[k]) for k in ("tau","estimate","bootstrap_lower","bootstrap_upper","B")] for r in pts]).T
        ax.plot(tau,y,color=color,lw=1.4)
        for small in (False,True):
            mask=(pools==3)==small
            ax.errorbar(tau[mask],y[mask],yerr=[(y-lo)[mask],(hi-y)[mask]],fmt=marker,color=color,
                        mfc="white" if small else color,ms=4,capsize=2.5,label=None if small else label)
    for threshold in (.5,1.):ax.axvline(threshold,ls=":",color=".55",lw=.8)
    ax.set(xlabel=r"Sample complexity $\tau=n/d^2$",ylabel=r"$(1+E_1/E_0)/\tau$",title="Landau susceptibility proxy",ylim=(0,None))
    # Keep the full bootstrap intervals in the data and clip only the view.
    top = 35
    ax.set_ylim(0, top)
    for row in rows:
        upper = float(row["bootstrap_upper"])
        if upper > top:
            tau = float(row["tau"])
            ax.plot(tau, top, marker="^", color=STYLES[row["model"]][1],
                    markersize=5, clip_on=False)
            ax.annotate(f"95% upper: {upper:.2f}", (tau, top),
                        xytext=(6, -5), textcoords="offset points",
                        va="top", fontsize=9)
    ax.grid(axis="y",alpha=.18)
    ax.legend(ncol=2,fontsize=9,frameon=False)
    for ext in ("png","pdf"):fig.savefig(out/("landau_susceptibility_proxy."+ext),dpi=230)
    plt.close(fig)

    with (root/'data/task_diversity.csv').open() as f:
        rows=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(6.4,4.5),layout="constrained")
    for k,marker in [(0.3,"o"),(0.5,"s"),(0.7,"^")]:
        xs=np.array([1.,1.05,1.1])
        ys=[];lower=[];upper=[]
        for x in xs:
            group=[r for r in rows if float(r["kappa"])==k and float(r["tau"])==x]
            ys.append(np.mean([float(r["E1_pool"]) for r in group]))
            lower.append(float(group[0]["ci_low"]));upper.append(float(group[0]["ci_high"]))
        ax.errorbar(xs,ys,yerr=[np.subtract(ys,lower),np.subtract(upper,ys)],marker=marker,capsize=3,label=rf"$\kappa={k}$")
    ax.set(title="Bias-free full KQV",xlabel=r"Sample complexity $\tau$",ylabel=r"$E_{1,\mathrm{IDG}}$",xticks=xs)
    ax.legend();ax.grid(axis="y",alpha=.2)
    fig.supxlabel("Conditional-Q fits at κ=0.5. Earlier training runs at κ=0.3 and 0.7.",fontsize=9)
    for ext in ("png","pdf"):fig.savefig(out/("bias_free_full_kqv_idg_three_kappa."+ext),dpi=230)
    plt.close(fig)

if __name__=="__main__":main()
