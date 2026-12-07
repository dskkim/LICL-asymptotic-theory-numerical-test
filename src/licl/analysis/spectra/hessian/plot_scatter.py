"""Draw complete checkpoint spectra; no histogram, subsampling or smoothing."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[5]/"results"/"spectra"/"hessian"
root.mkdir(parents=True,exist_ok=True)
with (root/"mode_counts.csv").open() as f:
    rows = list(csv.DictReader(f))
models = ["ridge", "qfirst", "affine"]
titles = ["Reduced linear attention", "Theory-full KQV (Q-first)", "Affine full KQV"]
colors = ["#1673ad", "#b35913", "#21805a"]
with np.load(root/"spectra.npz") as z:
    entries = []
    for row in rows:
        m,n,b = row["model"],int(row["n"]),int(row["pool"])
        h = np.sort(z[f"{m}_{n}_{b}"])
        assert len(h)==int(row["p"]) and np.isfinite(h).all()
        entries.append((m,n/900,b,h,float(row["shift"]),float(row["tolerance"])))
taus = sorted(set(v[1] for v in entries))
def power_tick(x,pos):
    if x==0: return "0"
    return ("−" if x<0 else "")+r"$10^{%d}$"%int(round(np.log10(abs(x))))
for objective in [True,False]:
    fig,axes = plt.subplots(2,3,figsize=(17,9),layout="constrained",height_ratios=[1.55,1])
    for j,(model,title,color) in enumerate(zip(models,titles,colors)):
        top,zoom=axes[:,j]
        top.set_yscale("symlog",linthresh=1e-10,linscale=.55)
        for m,t,b,h,shift,tol in entries:
            if m!=model:continue
            v=(h+shift if objective else h).copy()
            v[abs(v)<=tol]=0
            rng=np.random.default_rng(round(t*1000)+b)
            x=t+(b-1.5)*.006+rng.uniform(-.0027,.0027,len(v))
            top.scatter(x,v,s=1.6,color=color,alpha=.30,linewidths=0,rasterized=True)
            y=v/shift
            mask=(y>=(-.2 if objective else -1.2))&(y<=(3.25 if objective else 2.25))
            zoom.scatter(x[mask],y[mask],s=2,color=color,alpha=.40,linewidths=0,rasterized=True)
        lo,hi=top.get_ylim()
        ticks=[x for x in [-1e-4,-1e-6,-1e-8,-1e-10,0,1e-10,1e-8,1e-6,1e-4,1e-2,1,100,1e4,1e6] if lo<=x<=hi]
        top.yaxis.set_major_locator(FixedLocator(ticks));top.yaxis.set_major_formatter(FuncFormatter(power_tick))
        top.set_title(title,fontsize=15)
        for ax in (top,zoom):
            for x in [.5,1]:ax.axvline(x,ls=":",lw=.8,c=".5",zorder=0)
            ax.axhline(0,c=".4",lw=.75,zorder=0)
            ax.set_xlim(.27,1.43)
            ax.set_xticks(taus,labels=[f"{t:.2f}" for t in taus],rotation=55,fontsize=8)
            ax.grid(axis="y",alpha=.13);ax.minorticks_off()
            if model=="affine":
                for t in [.95,1.05]:ax.axvspan(t-.015,t+.015,color=".91",zorder=-2)
        zoom.set_ylim((-.2,3.25) if objective else (-1.2,2.25))
        zoom.set_yticks([0,1,2,3] if objective else [-1,0,1,2])
        zoom.axhline(1 if objective else -1,ls="--",lw=.8,c=".45",zorder=0)
        zoom.set_xlabel("Sample complexity τ")
    axes[0,0].set_ylabel("Hessian eigenvalue (signed log scale)")
    axes[1,0].set_ylabel("Eigenvalue / penalty shift (linear scale)")
    fig.suptitle(("Final training objective" if objective else "Training MSE at the same checkpoint")+"  |  individual Hessian eigenvalues",fontsize=18)
    fig.savefig(root/("scatter_objective.png" if objective else "scatter_mse.png"),dpi=160)
    plt.close(fig)

fig,axs=plt.subplots(4,4,figsize=(14,11),sharex=True,sharey=True,layout="constrained")
for ax,tau in zip(axs.flat,taus):
    for m,t,b,h,shift,tol in entries:
        if t!=tau:continue
        v=h+shift
        y=np.where(abs(v)<=tol,0,v)/shift
        rank=100*(np.arange(len(h))+.5)/len(h)
        mask=(y>=-.12)&(y<=3.15)
        ax.scatter(rank[mask],y[mask],color=colors[models.index(m)],s=1.2,alpha=.55,linewidths=0)
    ax.set(title=f"τ = {tau:.2f}",xlim=(0,100),ylim=(-.12,3.15),yticks=[0,1,2,3])
    ax.axhline(1,c=".65",ls="--",lw=.7,zorder=0);ax.grid(alpha=.15)
fig.supxlabel("Percentile among all eigenvalues of the checkpoint (ascending)")
fig.supylabel("Objective eigenvalue / penalty shift")
fig.suptitle("Multiplicity near zero and the ridge shift  |  four pools per condition",fontsize=16)
axs[0,0].legend(handles=[Line2D([],[],color=c,label=s) for c,s in zip(colors,titles)],fontsize=7,loc="upper right")
fig.savefig(root/"scatter_rank_zoom.png",dpi=150)
print(len(entries),sum(len(v[3]) for v in entries))
