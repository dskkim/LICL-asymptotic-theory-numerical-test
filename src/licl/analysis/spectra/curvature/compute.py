from pathlib import Path
import sys,os,csv
from concurrent.futures import ProcessPoolExecutor
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
root=Path(__file__).resolve().parents[5]
sys.path[:0]=[str(root/"src"),str(root/"scripts")]
from ordered_task_spectra import C,reference,folder,read,affine_hessian,np,derivatives
from scipy.linalg import eigvalsh
out = Path(__file__).resolve().parents[5]/"results"/"spectra"/"curvature"
out.mkdir(parents=True,exist_ok=True)

def compute(row):
    m=row["model"]
    n,b,r=[int(row[k]) for k in ("n","pool","dataset")]
    target=out/f"{m}_{n}_{b}.npy"
    if target.exists():return
    src=reference(n,b,r)
    key=f"n{n}_pool{b}_data{r}"
    ck=folder(n,b,r) if m=="qfirst" else src/"affine_full"/key
    a=read(ck/"accepted.json")
    with np.load(src/"data"/(key+".npz")) as data,np.load(ck/"baseline/latest.npz") as cp:
        assert a["certified"] and str(data["hash"])==a["train_hash"]==str(cp["train_hash"])
        G,q,y=[data[k].astype(float) for k in ("G","q","y")]
        if m=="affine":
            f,_,H,R=affine_hessian(cp["full_parameters"],G,q,y,return_residual=True,scale=C["affine_scale"],lam=0.)
        else:
            Q,K,v=cp["Q"],cp["K"],cp["V"][-1]
            u,g=q[:,:31],G[:,:31,:31]
            c=C["bias_free_scale"]
            f=c*np.sum((u@Q)*((g@v)@K),axis=1)
            W=2*c/n*np.einsum("n,na,nbc->abc",f-y,u,g,optimize=True)
            R=np.zeros((1953,1953))
            for i,j,block in [(0,961,np.kron(W@v,np.eye(31))),(0,1922,np.einsum("abc,bh->ahc",W,K).reshape(961,31)),(961,1922,np.einsum("abc,ah->bhc",W,Q).reshape(961,31))]:
                R[i:i+len(block),j:j+block.shape[1]]=block
                R[j:j+block.shape[1],i:i+len(block)]=block.T
        assert np.isclose(np.mean((f-y)**2),a["train_mse"],rtol=1e-6,atol=1e-13)
        assert np.allclose(R,R.T) and np.trace(R)==0
        norm=np.sum(R*R)
        vals=eigvalsh(R,overwrite_a=True,check_finite=False)
        assert np.isclose(vals@vals,norm,rtol=1e-9,atol=1e-26)
        np.save(target,vals)
if __name__=="__main__":
    rows=list(csv.DictReader((out.parent/"hessian/mode_counts.csv").open()))
    with ProcessPoolExecutor(3) as ex:
        for i,_ in enumerate(ex.map(compute,[a for a in rows if a["model"]!="ridge"])):
            if i%10==9:print(i+1,flush=True)
