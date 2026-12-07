"""Full-coordinate Hessians of certified checkpoints; unscaled MSE + training penalty."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from qfirst_pool_projection import ROOT,GRID,folder,reference,ids,read,save_json,np
from licl.model.affine import pred as affine_pred
from licl.training.optimization.affine_hessian import hessian as affine_hessian
from licl.model.bias_free import full_grad
from licl.model.reduced_linear_attention import features_from_gram
from licl.runtime.storage import fingerprint
from scipy.linalg import eigvalsh
from pathlib import Path
import csv
OUT=ROOT/"results/tables/ell9810_hessian_condition"
FIG=ROOT/"results/figures/ell9810_hessian_condition"
C=read(ROOT/"configs/ell9810_b4r4.json")
def matrix(model,cp,G,q,y):
    lam=C["lambda_nn"]
    if model=="Affine KQV":
        t=cp["full_parameters"];c=C["affine_scale"]
        f,_,H=affine_hessian(t,G,q,y,scale=c,lam=lam)
        def gradient(x):
            f,j=affine_pred(x,G,q,True,c)
            return 2*j.T@(f-y)/len(y)+lam*x
    else:
        G=G[:,:31,:31];q=q[:,:31];Q,K,v=cp["Q"],cp["K"],cp["V"][-1];c=C["bias_free_scale"]
        n,m=q.shape;l=q@Q;right=G@v;f=c*np.sum(l*(right@K),axis=1)
        J=c*np.column_stack(((q[:,:,None]*(right@K)[:,None,:]).reshape(n,-1),(right[:,:,None]*l[:,None,:]).reshape(n,-1),np.einsum("nij,nj->ni",G,l@K.T)))
        H=2/n*(J.T@J);H.flat[::len(H)+1]+=lam
        W=2*c/n*np.einsum("n,na,nbc->abc",f-y,q,G,optimize=True)
        cuts=[slice(0,m*m),slice(m*m,2*m*m),slice(2*m*m,None)]
        for i,j,B in [(0,1,np.kron(W@v,np.eye(m))),(0,2,np.einsum("abc,bh->ahc",W,K).reshape(m*m,m)),(1,2,np.einsum("abc,ah->bhc",W,Q).reshape(m*m,m))]:
            H[cuts[i],cuts[j]]+=B;H[cuts[j],cuts[i]]+=B.T
        t=np.r_[Q.ravel(),K.ravel(),v]
        def gradient(x):return full_grad(x[:m*m].reshape(m,m),x[m*m:2*m*m].reshape(m,m),x[-m:],G,q,y,c,lam)[1]
    vec=np.random.default_rng(91).normal(size=len(t));vec/=np.linalg.norm(vec)
    eps=1e-4
    fd=(gradient(t+eps*vec)-gradient(t-eps*vec))/(2*eps)
    err=np.linalg.norm(fd-H@vec)/max(np.linalg.norm(fd),1e-30)
    assert err<3e-5,err
    return eigvalsh(H,check_finite=False),lam,err
def record(ev,shift,err):
    hi=float(np.max(abs(ev)));a=float(np.min(abs(ev)));tol=len(ev)*np.finfo(float).eps*hi
    ans=dict(max_abs=hi,min_abs=a,min_signed=float(ev[0]),negative=int((ev< -tol).sum()),unresolved=int((abs(ev)<=tol).sum()),raw_ratio=hi/max(a,np.finfo(float).tiny),tol=tol,hvp_check=err)
    data=ev-shift;tol2=len(ev)*np.finfo(float).eps*max(abs(data))
    ans.update(data_min_abs=float(min(abs(data))),data_gap_positive=float(min(data[data>tol2])),data_null=int((abs(data)<=tol2).sum()),data_negative=int((data< -tol2).sum()))
    return ans
def main():
    OUT.mkdir(exist_ok=True,parents=True);FIG.mkdir(exist_ok=True,parents=True)
    rows=[]
    for n in GRID:
        for b in range(4):
            for r in ids(n,b):
                src=reference(n,b,r);key=f"n{n}_pool{b}_data{r}"
                with np.load(src/"data"/(key+".npz")) as z:
                    h=str(z["hash"]);assert h==fingerprint([z[s] for s in ("G","q","y")])
                    X=features_from_gram(z,30,C["ell"]);G,q,y=[z[s].astype(float) for s in ("G","q","y")]
                for model in ["reduced linear attention","Q-first KQV","Affine KQV"]:
                    f=OUT/f"{model.replace(' ','_')}_{key}.json"
                    if not f.exists():
                        if model=="reduced linear attention":
                            shift=2*C["lambda_theory"]/30
                            H=2*(X.T@X)/len(X);H.flat[::len(H)+1]+=shift
                            ev=eigvalsh(H,check_finite=False);err=0.
                        else:
                            d=folder(n,b,r) if model=="Q-first KQV" else src/"affine_full"/key
                            if not (d/"accepted.json").exists():continue
                            rec=read(d/"accepted.json")
                            assert rec["certified"] and rec["train_hash"]==h
                            with np.load(d/"baseline/latest.npz") as cp:
                                assert str(cp["train_hash"])==h
                                ev,shift,err=matrix(model,cp,G,q,y)
                        save_json(f,dict(model=model,n=n,tau=n/900,pool=b,dataset=r,**record(ev,shift,err)))
                    rows.append(read(f))
        print(n,len(rows),flush=True)
    with (OUT/"per_checkpoint.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7.3),layout="constrained")
    for m in ("reduced linear attention","Q-first KQV","Affine KQV"):
        rr=[a for a in rows if a["model"]==m]
        for ax,k,label in zip(axes.ravel(),("raw_ratio","unresolved","data_gap_positive","negative"),("Objective Hessian κ₂ (resolved only)","Numerically unresolved κ₂ (%)","MSE Hessian: smallest resolved positive eigenvalue","Objective Hessian: negative mode count")):
            med=[];lo=[];hi=[]
            for n in GRID:
                v=[(100*int(a[k]>0) if k=="unresolved" else a[k]) for a in rr if a["n"]==n and (k!="raw_ratio" or not a["unresolved"])]
                qs=np.quantile(v,[.25,.5,.75]) if v else [np.nan]*3
                lo.append(qs[0]);med.append(np.mean(v) if k=="unresolved" and v else qs[1]);hi.append(qs[2])
            ax.plot(np.array(GRID)/900,med,"o-",ms=3,label=m)
            if k!="unresolved":ax.fill_between(np.array(GRID)/900,lo,hi,alpha=.12)
            ax.set(xlabel="Sample complexity τ",ylabel=label)
            if k in ("raw_ratio","data_gap_positive"):ax.set_yscale("log")
    axes[0,0].legend(fontsize=8);fig.suptitle("κ = 0.5 · full-coordinate analytic Hessians · certified checkpoints")
    fig.savefig(FIG/"condition.png",dpi=170)
if __name__=="__main__":main()
