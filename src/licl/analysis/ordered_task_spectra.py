"""Ordered signed Hessian and GN spectra; task-span response at fixed context Gram."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from ell9810_hessian_condition import ROOT, GRID, folder, ids, reference, read, np, C, affine_hessian, fingerprint
from licl.model.affine import pred
from licl.model.reduced_linear_attention import features_from_gram
from licl.runtime.storage import save_npz
from scipy.linalg import eigh
import csv
from pathlib import Path

TAB=ROOT/"results/tables/ell9810_ordered_spectra"
FIG=ROOT/"results/figures/ell9810_ordered_spectra"
MODELS=["ridge","qfirst","affine"]
POINTS=[360,405,450,495,540,810,855,900,945,990,1080]
def derivatives(m,cp,G,q):
    if m=="ridge":return features_from_gram(dict(G=G,q=q),30,C["ell"])
    if m=="affine":return pred(cp["full_parameters"],G,q,True,C["affine_scale"])[1]
    g=G[:,:31,:31];q=q[:,:31];Q,K,v=cp["Q"],cp["K"],cp["V"][-1]
    l=q@Q;right=g@v;n=len(q)
    return C["bias_free_scale"]*np.column_stack(((q[:,:,None]*(right@K)[:,None,:]).reshape(n,-1),(right[:,:,None]*l[:,None,:]).reshape(n,-1),np.einsum("nij,nj->ni",g,l@K.T)))
def analyze(n,b,m,r):
    src=reference(n,b,r);key=f"n{n}_pool{b}_data{r}"
    f=folder(n,b,r) if m=="qfirst" else src/"affine_full"/key
    cp={}
    with np.load(src/"data"/(key+".npz")) as z:
        G=z["G"].astype(float);q=z["q"].astype(float);y=z["y"].astype(float)
        if m!="ridge":
            rec=read(f/"accepted.json");assert rec["certified"] and rec["train_hash"]==str(z["hash"])
            with np.load(f/"baseline/latest.npz") as v:cp={k:v[k] for k in v.files}
    J=derivatives(m,cp,G,q);GN=(2/n)*(J.T@J)
    shift=2*C["lambda_theory"]/30 if m=="ridge" else C["lambda_nn"]
    if m=="ridge":H=GN.copy()
    elif m=="affine":
        _,_,H=affine_hessian(cp["full_parameters"],G,q,y,scale=C["affine_scale"],lam=0.)
    else:
        H=GN.copy();Q,K,v=cp["Q"],cp["K"],cp["V"][-1];g=G[:,:31,:31];u=q[:,:31];c=C["bias_free_scale"];preds=c*np.sum((u@Q)*((g@v)@K),axis=1)
        W=(2*c/n)*np.einsum("n,na,nbc->abc",preds-y,u,g,optimize=True)
        for a,bb,B in [(0,961,np.kron(W@v,np.eye(31))),(0,1922,np.einsum("abc,bh->ahc",W,K).reshape(961,31)),(961,1922,np.einsum("abc,ah->bhc",W,Q).reshape(961,31))]:
            H[a:a+B.shape[0],bb:bb+B.shape[1]]+=B;H[bb:bb+B.shape[1],a:a+B.shape[0]]+=B.T
    pool=np.random.default_rng(C["pool_seed_base"]+b).normal(size=(15,30))
    basis=np.linalg.qr(pool.T,mode="complete")[0]
    with np.load(src/"data"/f"eval_pool{b}_idg.npz") as e:
        contexts=e["G"][:32].astype(float)
    # Query derivative is exactly linear after subtracting its query-constant part.
    gs=np.repeat(contexts,30,axis=0);probes=np.zeros((len(gs),32));probes[:,:30]=np.tile(basis.T,(len(contexts),1))
    A=derivatives(m,cp,gs,probes)
    if m=="affine":A[:,-1]=0 # additive output-bias derivative is query independent
    result={}
    for typ in ("h","gn"):
        if m=="ridge" and typ=="gn":
            for field in ("ev","span","energy","context_span"):result[typ+field]=result["h"+field]
            continue
        ev,U=eigh(H if typ=="h" else GN,driver="evd",check_finite=False)
        ev,U=ev[::-1],U[:,::-1]
        response=(A@U).reshape(len(contexts),30,-1)
        power=(response**2).mean(0);den=power.sum(0)
        frac=np.divide(power[:15].sum(0),den,out=np.full_like(den,np.nan),where=den>np.max(den)*1e-24)
        result.update({typ+"ev":ev,typ+"span":frac,typ+"energy":den})
        if m=="ridge":
            block=U.reshape(30,31,-1)[:,:30,:];p=np.einsum("li,aij->alj",basis[:,:15].T,block,optimize=True)
            denom=(block**2).sum((0,1));result[typ+"context_span"]=np.divide((p**2).sum((0,1)),denom,out=np.full_like(denom,np.nan),where=denom>1e-20)
    save_npz(TAB/f"{m}_{n}_{b}.npz",**result,shift=shift,dataset=r)
def main():
    TAB.mkdir(exist_ok=True,parents=True);FIG.mkdir(exist_ok=True,parents=True)
    for n in POINTS:
        for b in range(4):
            # Match dataset across models where an affine certificate exists.
            rr=list(ids(n,b));r=next((r for r in rr if (reference(n,b,r)/"affine_full"/f"n{n}_pool{b}_data{r}"/"accepted.json").exists()),rr[0])
            for m in MODELS:
                if m=="affine" and not (reference(n,b,r)/"affine_full"/f"n{n}_pool{b}_data{r}"/"accepted.json").exists():continue
                if not (TAB/f"{m}_{n}_{b}.npz").exists():analyze(n,b,m,r)
        print(n,flush=True)
if __name__=="__main__":main()
