"""Task-span coloring on context xy directions, complementary to query projection."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from ordered_task_spectra import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def context(n,b,m):
    srcfile=TAB/f"{m}_{n}_{b}.npz"
    if not srcfile.exists():return
    with np.load(srcfile) as saved:r=int(saved["dataset"])
    root=reference(n,b,r);key=f"n{n}_pool{b}_data{r}"
    with np.load(root/"data"/(key+".npz")) as z:G=z["G"].astype(float);q=z["q"].astype(float)
    f=folder(n,b,r) if m=="qfirst" else root/"affine_full"/key
    cp={}
    if m!="ridge":
        with np.load(f/"baseline/latest.npz") as z:cp={k:z[k] for k in z.files}
    J=derivatives(m,cp,G,q)
    U=np.linalg.qr(np.random.default_rng(C["pool_seed_base"]+b).normal(size=(15,30)).T,mode="complete")[0]
    # Unit changes of the symmetric xy block. Average over common IDG queries.
    with np.load(root/"data"/f"eval_pool{b}_idg.npz") as z:queries=z["q"][:32].astype(float)
    mats=np.zeros((30,32,32));mats[:,:30,30]=U.T;mats[:,30,:30]=U.T
    A=derivatives(m,cp,np.tile(mats,(len(queries),1,1)),np.repeat(queries,30,axis=0))
    if m=="affine":A[:,-1]=0
    if n<=J.shape[1]:
        sv,L=eigh(J@J.T,check_finite=False,driver="evd")
        sel=np.where(sv>J.shape[1]*EPS*sv[-1])[0][::-1]
        ev=2/n*sv[sel];response=(A@J.T)@(L[:,sel]/np.sqrt(sv[sel]))
    else:
        sv,V=eigh(J.T@J,check_finite=False,driver="evd")
        sel=np.where(sv>J.shape[1]*EPS*sv[-1])[0][::-1]
        ev=2/n*sv[sel];response=A@V[:,sel]
    power=np.mean(response.reshape(len(queries),30,-1)**2,axis=0);den=power.sum(0)
    fraction=np.divide(power[:15].sum(0),den,out=np.full_like(den,np.nan),where=den>max(den)*1e-24)
    save_npz(TAB/f"xy_{m}_{n}_{b}.npz",ev=ev,span=fraction)
EPS=np.finfo(float).eps
def main():
    import time
    for n in POINTS:
        for b in range(4):
            for m in MODELS:
                if m=="affine" and not any((reference(n,b,r)/"affine_full"/f"n{n}_pool{b}_data{r}"/"accepted.json").exists() for r in ids(n,b)):continue
                while not (TAB/f"{m}_{n}_{b}.npz").exists():time.sleep(2)
                context(n,b,m)
    fig,axes=plt.subplots(3,len(POINTS[:5]),figsize=(13,7.2),sharey="row",layout="constrained")
    for i,m in enumerate(MODELS):
        for j,n in enumerate(POINTS[:5]):
            with np.load(TAB/f"xy_{m}_{n}_0.npz") as z:ev=z["ev"];color=z["span"]
            ax=axes[i,j];ax.scatter(np.arange(len(ev))+1,ev,c=color,cmap="viridis",vmin=0,vmax=1,s=3);ax.set_yscale("log")
            if j==0:ax.set_ylabel(m+" · GN eigenvalue")
            if i==0:ax.set_title(f"τ={n/900:.2f}")
            if i==2:ax.set_xlabel("rank")
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap="viridis"),ax=axes,label="Context xy response energy in task span",shrink=.8)
    fig.suptitle("Task-span sensitivity of the context xy statistic · pool 0")
    fig.savefig(FIG/"xy_cross.png",dpi=165)
if __name__=="__main__":main()
