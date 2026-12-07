"""Empirical spectra on the existing kappa=0.5 checkpoint grid."""
from pathlib import Path
import os
import sys
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
project = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(project / "src"), str(project / "scripts")]
from ell9810_hessian_condition import GRID, C, matrix, folder, reference, ids, read, features_from_gram, np, fingerprint, eigvalsh
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
out = Path(__file__).resolve().parents[5]/"results"/"spectra"/"hessian"
out.mkdir(parents=True,exist_ok=True)
cache = project / "results/tables/ell9810_ordered_spectra"
models = ["ridge", "qfirst", "affine"]
names = ["Reduced linear attention", "Theory-full KQV (Q-first)", "Affine full KQV"]
records = []
spectra = {}
for n in sorted(GRID):
    for b in range(4):
        choices = list(ids(n,b))
        def affine_dir(r):
            return reference(n,b,r) / "affine_full" / f"n{n}_pool{b}_data{r}"
        r = next((i for i in choices if (affine_dir(i)/"accepted.json").exists()), choices[0])
        key = f"n{n}_pool{b}_data{r}"
        for m in models:
            source = cache/f"{m}_{n}_{b}.npz"
            if source.exists():
                with np.load(source) as z:
                    h, shift = z["hev"], float(z["shift"])
                    assert int(z["dataset"]) == r
            else:
                ck = folder(n,b,r) if m=="qfirst" else affine_dir(r)
                if m!="ridge" and not (ck/"accepted.json").exists():
                    continue
                with np.load(reference(n,b,r)/"data"/(key+".npz")) as z:
                    G,q,y = (z[k].astype(float) for k in ("G","q","y"))
                    assert str(z["hash"]) == fingerprint([z[k] for k in ("G","q","y")])
                    if m=="ridge":
                        X = features_from_gram(z,30,C["ell"]).astype(float)
                        h = eigvalsh(2*(X.T@X)/n)
                        shift = 2*C["lambda_theory"]/30
                    else:
                        rec=read(ck/"accepted.json")
                        assert rec["certified"] and rec["train_hash"]==str(z["hash"])
                        with np.load(ck/"baseline/latest.npz") as cp:
                            assert str(cp["train_hash"])==rec["train_hash"]
                            vals,shift,err=matrix("Affine KQV" if m=="affine" else "Q-first KQV",cp,G,q,y)
                        h=vals-shift
            mu=h+shift
            tol=len(mu)*np.finfo(float).eps*max(abs(mu).max(),abs(h).max())
            assert np.isfinite(h).all()
            null=int((abs(h)<=tol).sum())
            if m=="ridge":
                assert null==max(0,len(h)-n) and h.min() >= -tol
            spectra[m,n,b]=h,shift,tol
            records.append(dict(model=m,n=n,tau=n/900,pool=b,dataset=r,p=len(h),shift=shift,tolerance=tol,
                objective_negative=int((mu < -tol).sum()),objective_zero=int((abs(mu)<=tol).sum()),
                mse_negative=int((h < -tol).sum()),mse_zero=null,objective_min=mu.min(),objective_max=mu.max()))
    print(n,len(records),flush=True)
with (out/"mode_counts.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
np.savez_compressed(out/"spectra.npz",**{f"{m}_{n}_{b}":h for (m,n,b),(h,s,t) in spectra.items()})
ns=np.array(sorted(GRID)); tau=ns/900
ys=np.r_[tau[0]-(tau[1]-tau[0])/2,(tau[:-1]+tau[1:])/2,tau[-1]+(tau[-1]-tau[-2])/2]
def heat(ax,m,kind,sign,bins):
    rows=[]
    for n in ns:
        pool=[]
        for b in range(4):
            if (m,n,b) not in spectra:continue
            h,shift,tol=spectra[m,n,b]
            s=sign*(h if kind=="mse" else h+shift)
            pool.append(np.histogram(s[s>tol],bins)[0]/len(h))
        row=np.mean(pool,axis=0) if pool else np.full(len(bins)-1,np.nan)
        if pool and row.max()>0:row/=row.max()
        rows.append(row)
    ax.set_facecolor("#bbbbbb")
    im=ax.pcolormesh(bins,ys,np.array(rows),cmap="magma",norm=Normalize(0,1),shading="flat",rasterized=True)
    ax.set_xscale("log");ax.set_yticks(tau,labels=[f"{v:.2f}" for v in tau],fontsize=7)
    for v in (.5,1):ax.axhline(v,ls="--",color="#69c9dd",lw=.8)
    return im
def edges(kind,sign):
    parts=[]
    for h,shift,tol in spectra.values():
        s=sign*(h if kind=="mse" else h+shift)
        if (s>tol).any():parts.append(s[s>tol])
    return np.logspace(np.floor(np.log10(min(a.min() for a in parts))),np.ceil(np.log10(max(a.max() for a in parts))),145)
for kind in ("objective","mse"):
    fig,axes=plt.subplots(2,3,figsize=(14,8.3),layout="constrained",sharey=True)
    for i,sign in enumerate([1,-1]):
        bins=edges(kind,sign)
        for j,m in enumerate(models):
            ax=axes[i,j];im=heat(ax,m,kind,sign,bins)
            if i==0:
                ax.set_title(names[j])
                if kind=="objective":
                    ax.axvline(next(s for (model,n,b),(h,s,t) in spectra.items() if model==m),color="#52d58a",lw=.9,ls=":")
            if j==0:ax.set_ylabel("Sample complexity τ")
            ax.set_xlabel("Positive eigenvalue" if sign==1 else "Magnitude of negative eigenvalue")
    fig.colorbar(im,ax=axes,label="Density per log interval / row maximum",shrink=.8)
    fig.suptitle(("Regularized training objective" if kind=="objective" else "Training MSE at the fitted parameters")+"  ·  exact Hessian spectrum\nκ = 0.5, ℓ = 9810   |   dashed: τ = 0.5, 1   |   grey: no checkpoint"+("   |   dotted: penalty shift" if kind=="objective" else ""),fontsize=13)
    fig.savefig(out/f"{kind}.png",dpi=150)
    plt.close(fig)
print("Done",flush=True)
