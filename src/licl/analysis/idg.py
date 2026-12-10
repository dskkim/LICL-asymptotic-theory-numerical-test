"""Reproduce the kappa=0.5 IDG figure from public pool-level observations."""
import csv
import itertools
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"src"))
from licl.analysis.theory.vectorized import curve_array
DATA = ROOT/"data"
STYLES = {"reduced_linear_attention": ("Reduced linear attention", "#107650", "s"),
          "bias_free": ("Bias-free full KQV", "#8446a2", "o"),
          "affine_full": ("Affine full KQV", "#176ab0", "D")}

def main():
    groups = {}
    with (DATA/"pools.csv").open() as source:
        for row in csv.DictReader(source):
            group = groups.setdefault((row["model"],float(row["tau"])), {})
            pool = int(row["pool"])
            assert pool not in group
            group[pool] = float(row["E1_pool"])
    t = np.linspace(.3,1.4,2601)
    theory = curve_array(t,2e-5,1/300,.5,.3)["idg_E1"]
    fig, axes = plt.subplots(1,2,figsize=(10.6,4.75),gridspec_kw={"width_ratios":[1.4,1]})
    for ax in axes:
        ax.plot(t,theory,"k--",label="Asymptotic theory",lw=1.4)
        for model,(label,color,marker) in STYLES.items():
            x,y,low,high,size=[],[],[],[],[]
            for (m,tau),pools in sorted(groups.items()):
                if m!=model: continue
                values=np.array(list(pools.values()))
                B=len(values)
                indices=np.array(list(itertools.product(range(B),repeat=B)))
                lo,hi=np.quantile(values[indices].mean(1),[.025,.975])
                x.append(tau);y.append(values.mean());low.append(lo);high.append(hi);size.append(B)
            x,y,low,high,size=map(np.asarray,(x,y,low,high,size))
            ax.plot(x,y,color=color,lw=1.4)
            for small in (False,True):
                mask=(size==3)==small
                ax.errorbar(x[mask],y[mask],yerr=[(y-low)[mask],(high-y)[mask]],fmt=marker,color=color,
                            mfc="white" if small else color,label=None if small else label,ms=4,capsize=2.5)
        for u in (.5,1):ax.axvline(u,color=".6",lw=.8,ls=":",zorder=0)
        ax.set(xlabel=r"Sample complexity $\tau=n/d^2$",ylabel=r"$E_{1,\mathrm{IDG}}$")
        ax.spines[["right","top"]].set_visible(False);ax.grid(axis="y",alpha=.2)
    axes[0].set(xlim=(.28,1.42),ylim=(0,None),title="(a)  Full range")
    axes[1].set(xlim=(.35,.69),ylim=(.38,1.13),title="(b)  Crossover region")
    fig.suptitle("IDG fluctuation error",fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.92),ncol=4,frameon=False)
    fig.subplots_adjust(top=.73,bottom=.18,wspace=.26)
    fig.text(.5,.035,"95% pool bootstrap intervals. Open markers: 3 pools.",ha="center",fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(ROOT/"results/figures"/("idg_fluctuation_error."+ext),dpi=220,bbox_inches="tight")
    plt.close(fig)
    print(f"{len(groups)} model/tau points -> {ROOT/'results/figures'}")
if __name__=="__main__":main()
