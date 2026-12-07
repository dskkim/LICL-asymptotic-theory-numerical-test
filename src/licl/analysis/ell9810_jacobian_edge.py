"""Positive spectral edge of the unregularized training prediction Jacobian Gram."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from ell9810_hessian_condition import *
from licl.model.affine import pred as affine_pred
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    rows=[]
    for n in GRID:
        for b in range(4):
            # One certified realization per pool for this secondary diagnostic.
            for model in ["reduced linear attention","Q-first KQV","Affine KQV"]:
                for r in ids(n,b):
                    key=f"n{n}_pool{b}_data{r}";src=reference(n,b,r)
                    folder_cp=folder(n,b,r) if model=="Q-first KQV" else src/"affine_full"/key
                    if model!="reduced linear attention" and not (folder_cp/"accepted.json").exists():continue
                    with np.load(src/"data"/(key+".npz")) as z:
                        G=z["G"].astype(float);q=z["q"].astype(float)
                        if model=="reduced linear attention":J=features_from_gram(z,30,C["ell"])
                        else:assert read(folder_cp/"accepted.json")["train_hash"]==str(z["hash"])
                    if model!="reduced linear attention":
                        with np.load(folder_cp/"baseline/latest.npz") as z:
                            if model=="Affine KQV":_,J=affine_pred(z["full_parameters"],G,q,True,C["affine_scale"])
                            else:
                                Q,K,v=z["Q"],z["K"],z["V"][-1];G=G[:,:31,:31];q=q[:,:31];l=q@Q;rt=G@v
                                J=C["bias_free_scale"]*np.column_stack(((q[:,:,None]*(rt@K)[:,None,:]).reshape(n,-1),(rt[:,:,None]*l[:,None,:]).reshape(n,-1),np.einsum("nij,nj->ni",G,l@K.T)))
                    gram=J@J.T if len(J)<=J.shape[1] else J.T@J
                    ev=eigvalsh(gram*(2/n),check_finite=False);tol=ev[-1]*max(J.shape)*np.finfo(float).eps
                    pos=ev[ev>tol]
                    rows.append(dict(model=model,tau=n/900,pool=b,dataset=r,dimension=J.shape[1],rank=len(pos),top=pos[-1],positive_edge=pos[0],condition_active=pos[-1]/pos[0],tolerance=tol))
                    break
    with (OUT/"jacobian_gram.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    for model in ("reduced linear attention","Q-first KQV","Affine KQV"):
        for ax,k in zip(axes,("positive_edge","condition_active")):
            med=[]
            for n in GRID:
                vals=[a[k] for a in rows if a["tau"]==n/900 and a["model"]==model]
                med.append(np.median(vals) if vals else np.nan)
            ax.plot(np.array(GRID)/900,med,"o-",ms=4,label=model)
    for ax,l in zip(axes,("Smallest resolved positive eigenvalue","Condition on resolved positive spectrum")):
        ax.set(yscale="log",xlabel="Sample complexity τ",ylabel=l);ax.legend(fontsize=8)
    fig.suptitle("Unregularized Gauss–Newton matrix · median over task pools")
    fig.savefig(FIG/"gauss_newton.png",dpi=175)
if __name__=="__main__":main()
