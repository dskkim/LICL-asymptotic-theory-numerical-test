from pathlib import Path
import sys,os,csv
from concurrent.futures import ProcessPoolExecutor
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
root=Path(__file__).resolve().parents[5]
sys.path[:0]=[str(root/"src"),str(root/"scripts")]
from ordered_task_spectra import C,reference,folder,read,affine_hessian,np,derivatives
from scipy.linalg import eigvalsh
out = Path(__file__).resolve().parents[5]/"results"/"spectra"/"relative"
out.mkdir(parents=True,exist_ok=True)

from qfirst_pool_projection import datafile
from licl.model.affine import unpack_full
from scipy.linalg import qr, solve_triangular

def rotations(X):
    sv=np.linalg.svd(X,compute_uv=False)
    k=X.shape[1]
    r=int(np.sum(sv>sv[0]*1e-7))
    return r*(2*k-r-1)//2

def compute(row):
    m=row["model"]
    n,b,r=[int(row[k]) for k in ("n","pool","dataset")]
    target=out/f"{m}_{n}_{b}_{r}.npz"
    assert target.exists()
    src=reference(n,b,r)
    key=f"n{n}_pool{b}_data{r}"
    ck=folder(n,b,r) if m=="qfirst" else src/"affine_full"/key
    a=read(ck/"accepted.json")
    with np.load(datafile(n,b,r) if m=="qfirst" else src/"data"/(key+".npz")) as data,np.load(ck/"baseline/latest.npz") as cp:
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
        J=derivatives(m,cp,G,q)
        if m=="affine":
            Q,K,V,ro,bias=unpack_full(cp["full_parameters"])
            count=rotations(np.vstack([Q,K]))+rotations(np.vstack([V,ro]))
        else:
            count=rotations(np.vstack([Q,K]))
        eta=C["lambda_nn"]
        B=2*(J.T@J)/n
        B.flat[::len(B)+1]+=eta
        other=eigvalsh(R,B,check_finite=False)
        vals=np.load(target)["vals"]
        print(m,n,np.max(abs(other-vals)),abs(other[465]-vals[465]),flush=True)
for m,n in [("qfirst",945),("affine",990)]:
    compute(dict(model=m,n=n,pool=0,dataset=0))
