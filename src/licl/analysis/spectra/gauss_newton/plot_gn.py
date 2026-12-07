from pathlib import Path
import sys, csv
root=Path(__file__).resolve().parents[5]
sys.path[:0]=[str(root/"src"),str(root/"scripts")]
from ordered_task_spectra import MODELS, GRID, TAB, folder, reference, ids, read, derivatives, np, fingerprint
from scipy.linalg import eigvalsh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = Path(__file__).resolve().parents[5]/"results"/"spectra"/"gauss_newton"
out.mkdir(parents=True,exist_ok=True)
spectra={}; records=[]
for n in sorted(GRID):
    for b in range(4):
        rr=list(ids(n,b))
        def aff(r):
            return reference(n,b,r)/"affine_full"/f"n{n}_pool{b}_data{r}"
        r=next((i for i in rr if (aff(i)/"accepted.json").exists()),rr[0])
        for m in MODELS:
            f=TAB/f"{m}_{n}_{b}.npz"
            if f.exists():
                with np.load(f) as z:
                    assert int(z["dataset"])==r
                    vals=z["gnev"]; p=len(vals)
            else:
                ck=folder(n,b,r) if m=="qfirst" else aff(r)
                if m!="ridge" and not (ck/"accepted.json").exists(): continue
                with np.load(reference(n,b,r)/"data"/f"n{n}_pool{b}_data{r}.npz") as z:
                    G,q=z["G"].astype(float),z["q"].astype(float)
                    if m=="ridge": J=derivatives(m,{},G,q)
                    else:
                        rec=read(ck/"accepted.json")
                        with np.load(ck/"baseline/latest.npz") as cp:
                            assert rec["certified"] and str(cp["train_hash"])==rec["train_hash"]==str(z["hash"])
                            J=derivatives(m,cp,G,q)
                p=J.shape[1]
                gram=J@J.T if n<p else J.T@J
                vals=eigvalsh(2*gram/n)
            tol=p*np.finfo(float).eps*max(vals)
            v=np.sort(vals[vals>tol])[::-1]
            assert len(v)<=min(n,p)
            spectra[m,n,b]=v
            ranks=np.arange(1,len(v))
            gaps=v[:-1]/v[1:]
            keep=(ranks>=.02*len(v))&(ranks<=.98*len(v))
            i=np.argmax(np.where(keep,gaps,-np.inf))
            records.append(dict(model=m,n=n,tau=n/900,pool=b,dataset=r,rank=len(v),p=p,tol=tol,
                edge=v[-1],largest=v[0],gap=gaps[i],gap_rank=i+1,lower=v[i+1],upper=v[i],
                ratio450=gaps[449] if len(gaps)>=450 else np.nan,
                ratio480=gaps[479] if len(gaps)>=480 else np.nan))
    print(n,flush=True)
with (out/"gap_by_pool.csv").open("w",newline="") as f:
    wr=csv.DictWriter(f,fieldnames=records[0]);wr.writeheader();wr.writerows(records)
np.savez_compressed(out/"positive_spectra.npz",**{f"{m}_{n}_{b}":v for (m,n,b),v in spectra.items()})
ns=sorted(GRID); ts=np.array(ns)/900
titles=["Reduced linear attention: feature spectrum","Theory-full KQV: Q-first","Affine full KQV"]
colors=["#1170aa","#c35e18","#208466"]
fig,axs=plt.subplots(1,3,figsize=(16,6.4),layout="constrained",sharey=True)
for ax,m,title,col in zip(axs,MODELS,titles,colors):
    for (mm,n,b),v in spectra.items():
        if mm!=m:continue
        jitter=np.random.default_rng(n+b).uniform(-.003,.003,len(v))
        ax.scatter(n/900+.007*(b-1.5)+jitter,v,s=2.1,alpha=.36,color=col,linewidths=0)
    ax.set_yscale("log");ax.set(title=title,xlabel="Sample complexity τ")
    ax.set_xticks(ts,labels=[f"{t:.2f}" for t in ts],rotation=60,fontsize=8)
    for t in (.5,1):ax.axvline(t,ls=":",lw=1,c=".35",zorder=0)
    if m=="affine":
        for t in (.95,1.05):ax.axvspan(t-.019,t+.019,color=".9",zorder=-2)
axs[0].set_ylabel("Resolved positive eigenvalue · training MSE units")
fig.savefig(out/"gn_scatter.png",dpi=175);plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(14,7),layout="constrained",sharex=True,sharey="row")
for j,(m,title,col) in enumerate(zip(MODELS,titles,colors)):
    for ax,key in zip(axs[:,j],["edge","gap"]):
        for b in range(4):
            series=[next((d[key] for d in records if d["n"]==n and d["model"]==m and d["pool"]==b),np.nan) for n in ns]
            ax.plot(ts,series,"o-",color=col,ms=3,lw=1,alpha=.55)
        ax.set_yscale("log");ax.grid(axis="y",alpha=.2)
        for t in (.5,1):ax.axvline(t,ls=":",lw=.8,c=".4")
        ax.set_xticks(ts,labels=[f"{t:.2f}" for t in ts],rotation=60,fontsize=7)
    axs[0,j].set_title(title)
    axs[1,j].axhline(1,c=".4",lw=.6);axs[1,j].set_xlabel("Sample complexity τ")
axs[0,0].set_ylabel("Smallest resolved positive eigenvalue");axs[1,0].set_ylabel("Largest adjacent ratio · inner 96%")
fig.savefig(out/"gn_gap.png",dpi=165);plt.close(fig)
for m in MODELS:
    for n in ns:
        rows=[d for d in records if d["model"]==m and d["n"]==n]
        if rows:
            print(m,n,*[float("%.3g"%np.median([d[k] for d in rows])) for k in ("edge","gap","gap_rank","rank","ratio450","ratio480")])
