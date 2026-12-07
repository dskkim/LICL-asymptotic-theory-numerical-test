"""Show checkpoint eigenspectra; separate unresolved and degenerate directions."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from ordered_task_spectra import TAB,FIG,MODELS,POINTS,np,csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import json
MODELNAMES=["reduced linear attention","Q-first KQV","Affine KQV"]
EPS=np.finfo(float).eps
def load(m,n,b):
    p=TAB/f"{m}_{n}_{b}.npz"
    if not p.exists():return None
    with np.load(p) as z:return {k:z[k] for k in z.files}
def draw(typ,ns,b,side="query"):
    fig,axs=plt.subplots(3,len(ns),figsize=(2.35*len(ns)+1,7.7),layout="constrained",sharey="row")
    for i,m in enumerate(MODELS):
        for j,n in enumerate(ns):
            ax=axs[i,j];z=load(m,n,b)
            if i==0:ax.set_title(f"τ = {n/900:.2f}")
            if j==0:ax.set_ylabel(MODELNAMES[i]+"\neigenvalue")
            if i==2:ax.set_xlabel("rank")
            if z is None:
                ax.text(.5,.5,"No certificate",ha="center",transform=ax.transAxes,fontsize=8);continue
            ev=z[typ+"ev"].copy()
            if typ=="h":ev+=float(z["shift"])
            tol=len(ev)*EPS*np.max(abs(ev))
            # Adjacent nearly equal roots have no unique individual basis.
            deg=np.abs(np.diff(ev))<=4*tol
            ambiguous=(np.r_[deg,False]|np.r_[False,deg]|(abs(ev)<=tol))
            order=np.argsort(-np.abs(ev),kind="stable");val=ev[order];fr=z[typ+"span"][order]
            if typ=="gn":
                order=order[val>tol];val=ev[order];fr=z[typ+"span"][order];ax.set_yscale("log")
            else:ax.set_yscale("symlog",linthresh=1e-8)
            r=np.arange(1,len(order)+1);ok=~ambiguous[order]&np.isfinite(fr)
            ax.scatter(r[~ok],val[~ok],s=1,color=".72",rasterized=True)
            ax.scatter(r[ok],val[ok],s=2,c=fr[ok],cmap="viridis",vmin=0,vmax=1,rasterized=True)
            for cut in ([450,480] if n<=540 else [900,930]):
                if cut<=len(order):ax.axvline(cut,lw=.6,color="#9d4e31",ls=":")
            ax.tick_params(labelsize=7)
    label="Training objective Hessian (signed values, ranked by magnitude)" if typ=="h" else "Gauss–Newton (resolved positive spectrum)"
    fig.suptitle(f"{label} · κ = 0.50 · pool {b}\nGray: unresolved/degenerate or negligible query response")
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap="viridis"),ax=axs,label="Query-response energy in task span",shrink=.8)
    return fig
def main():
    rows=[]
    for m in MODELS:
        for n in POINTS:
            for b in range(4):
                z=load(m,n,b)
                if z is None:continue
                for typ in ("h","gn"):
                    ev=z[typ+"ev"];ev=ev+(float(z["shift"]) if typ=="h" else 0)
                    tol=EPS*len(ev)*np.max(abs(ev));v=ev[ev>tol];rat=v[:-1]/v[1:];idx=np.arange(14,len(v)-15)
                    best=idx[np.argmax(rat[idx])]
                    row=dict(model=m,n=n,pool=b,dataset=int(z["dataset"]),matrix=typ,rank_positive=len(v),edge=v[-1],max_interior_ratio=rat[best],max_interior_rank=best+1)
                    for cut in [450,480,900,930]:
                        row["ratio"+str(cut)]=rat[cut-1] if len(v)>cut else np.nan
                    rows.append(row)
    with (TAB/"gap_scan.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with PdfPages(FIG/"all_pool_spectra.pdf") as pdf:
        for typ in ("gn","h"):
            for b in range(4):
                for label,ns in [('cross',POINTS[:5]),('interp',POINTS[5:])]:
                    fig=draw(typ,ns,b);pdf.savefig(fig)
                    if b==0:fig.savefig(FIG/f"{typ}_{label}.png",dpi=155)
                    plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(10.5,7),layout="constrained")
    for m in MODELS:
        for ax,k in zip(axs.flat,["ratio450","ratio480","max_interior_ratio","edge"]):
            ns=POINTS[:5] if k in ["ratio450","ratio480"] else POINTS
            med=[];lo=[];hi=[]
            for n in ns:
                a=[r[k] for r in rows if r['model']==m and r['matrix']=='gn' and r['n']==n and np.isfinite(r[k])]
                q=np.quantile(a,[0,.5,1]) if a else np.full(3,np.nan);lo.append(q[0]);med.append(q[1]);hi.append(q[2])
            x=np.array(ns)/900
            ax.plot(x,med,'o-',ms=4,label=m);ax.fill_between(x,lo,hi,alpha=.12)
    for ax,title in zip(axs.flat,["Adjacent ratio at rank 450","Adjacent ratio at rank 480","Largest interior adjacent ratio","Smallest resolved positive eigenvalue"]):
        ax.set(title=title,xlabel="τ",yscale="log")
    axs[1,1].legend(fontsize=8);fig.suptitle("Gauss–Newton gap diagnostics · median and range across pools")
    fig.savefig(FIG/"gap_scan.png",dpi=165);plt.close(fig)
if __name__=="__main__":main()
