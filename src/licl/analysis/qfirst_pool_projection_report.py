"""Analysis of stored qfirst_pool_projection predictions."""
from pathlib import Path
import sys
_scripts = str(Path(__file__).resolve().parents[3] / "scripts")
if _scripts not in sys.path:
    sys.path.append(_scripts)
from qfirst_pool_projection import CFG, OUT, PEAK, ROOT, RUN, GRID, read, pool, ids, folder, datafile, save_json, fingerprint, features_from_gram, ridge_cholesky, pool_bootstrap, np

def analyze(n,br):
    c=read(CFG);d=c["d"];ell=c["ell"];out=[]
    for b in range(br):
        U=np.linalg.qr(pool(b,c).T,mode="reduced")[0];P=U@U.T
        with np.load(PEAK/"data"/f"eval_pool{b}_idg.npz") as e:
            H=features_from_gram(e,d,ell);h=str(e["hash"])
            q=e["q"][:,:d+1].astype(float);g=e["G"][:,:d+1,d].astype(float)
        preds=[];norms=[];blocks=[]
        for r in (ids(n,b) if br==4 else range(br)):
            f=folder(n,b,r);rec=read(f/"accepted.json")
            assert rec["certified"] and rec["eval_hashes"]["idg"]==h
            with np.load(datafile(n,b,r)) as z:
                assert rec["train_hash"]==str(z["hash"])==fingerprint([z[k] for k in ("G","q","y")])
                X=features_from_gram(z,d,ell); y=z["y"].astype(float)
            gr=ridge_cholesky(X,y,d,c["lambda_theory"]); residual=X.T@(X@gr-y)+len(y)*c["lambda_theory"]/d*gr
            assert np.linalg.norm(residual)<1e-8*np.linalg.norm(X.T@y)
            gr=gr.reshape(d,d+1)
            with np.load(f/"baseline/latest.npz") as cp:
                M=cp["Q"]@cp["K"].T;v=cp["V"][-1,-1];scale=c["bias_free_scale"]*v
                gf=M[:d].copy()*scale*ell/(ell+1);gf[:,:d]/=d
                fh=H@gf.ravel()
                np.testing.assert_allclose(fh,scale*((q@M)*g).sum(1),rtol=1e-9,atol=1e-9)
            diff=gf-gr;par=P@diff;perp=diff-par
            with np.load(rec["predictions"]) as z:
                assert str(z["idg_hash"])==h
                full=z["idg"].copy()
            parts=np.stack([H@gr.ravel(),H@par.ravel(),H@perp.ravel(),full-fh])
            np.testing.assert_allclose(parts.sum(0),full,atol=1e-9)
            preds.append(parts)
            norms.append([np.sum(par**2),np.sum(perp**2),np.sum(gr**2)])
            blocks.append([np.sum((a[:,:d]@p)**2) for a in (par,perp) for p in (P,np.eye(d)-P)]+[np.sum(a[:,d]**2) for a in (par,perp)])
        a=np.array(preds);a-=a.mean(axis=0);cov=np.einsum("rij,rkj->ik",a,a)/((br-1)*a.shape[-1])
        norm=np.mean(norms,axis=0)
        out.append(dict(pool=b,squared_norms=norm.tolist(),spatial_blocks=np.mean(blocks,axis=0).tolist(),cov=cov.tolist(),E1=float(cov.sum())))
    dest=OUT/"analysis"/f"b{br}r{br}_n{n}.json"
    save_json(dest,dict(n=n,B=br,R=br,pools=out))
    return out
def plot(br):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=[]
    for n in GRID:
        p=OUT/"analysis"/f"b{br}r{br}_n{n}.json"
        if not p.exists():continue
        a=read(p)["pools"];norm=np.array([r["squared_norms"] for r in a])
        cov=np.array([r["cov"] for r in a]);vals=cov.sum(axis=(1,2))
        rows.append([n/900,np.sqrt(norm[:,0].sum()/norm[:,2].sum()),np.sqrt(norm[:,1].sum()/norm[:,2].sum()),*cov[:,[1,2],[1,2]].mean(0),vals.mean(),*pool_bootstrap(vals)])
    if not rows:return
    dest=ROOT/"results/figures"/RUN;dest.mkdir(exist_ok=True,parents=True)
    t=np.array(rows).T
    fig,axes=plt.subplots(1,3,figsize=(13,4.2),layout="constrained")
    for ax,idx,ylabel in zip(axes[:2],[(1,2),(3,4)],["Relative RMS coefficient difference","IDG variance of prediction difference"]):
        for k,label in zip(idx,["Task span","Orthogonal complement"]):ax.plot(t[0],t[k],"o-",ms=4,label=label)
        ax.set(ylabel=ylabel,yscale="log");ax.legend(fontsize=8)
    axes[2].errorbar(t[0],t[5],yerr=[t[5]-t[6],t[7]-t[5]],fmt="o-",capsize=2)
    axes[2].set_ylabel("Full model IDG E1 (95% pool bootstrap)")
    for ax in axes:ax.set_xlabel("Sample complexity τ")
    fig.suptitle(f"Q-first theory-full KQV · {br} pools × {br} datasets")
    fig.savefig(dest/f"projection_b{br}r{br}.png",dpi=175);plt.close(fig)
