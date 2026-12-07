from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
from qfirst_pool_projection import *
from licl.model.bias_free import predict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ns=[900,945,990]
covs=[]
detail=[]
for n in ns:
    by=[]
    for b in range(6):
        c=read(CFG);d=c["d"];ell=c["ell"]
        U=np.linalg.qr(pool(b,c).T,mode="reduced")[0];P=U@U.T
        with np.load(PEAK/"data"/f"eval_pool{b}_idg.npz") as e:
            G=e["G"][:,:31,:31].astype(float);q=e["q"][:,:31].astype(float)
            H=features_from_gram(e,d,ell);eh=str(e["hash"])
        assert np.all(q[:,-1]==0)
        qp=q.copy();qp[:,:d]=q[:,:d]@P
        parts=[]
        for r in range(6):
            f=folder(n,b,r);rec=read(f/"accepted.json")
            assert rec["certified"] and eh==rec["eval_hashes"]["idg"]
            with np.load(datafile(n,b,r)) as z:
                assert str(z["hash"])==rec["train_hash"]
                gr=ridge_cholesky(features_from_gram(z,d,ell),z["y"],d,c["lambda_theory"]).reshape(d,-1)
            with np.load(f/"baseline/latest.npz") as cp:
                Q,K,v=cp["Q"],cp["K"],cp["V"][-1]
            scale=c["bias_free_scale"]
            with np.load(rec["predictions"]) as z: full=z["idg"]
            ridge=H@gr.ravel();fp=predict(Q,K,v,G,qp,scale);rp=H@(P@gr).ravel()
            np.testing.assert_allclose(fp+predict(Q,K,v,G,q-qp,scale),full,atol=1e-9)
            gf=(Q@K.T)[:d]*scale*v[-1]*ell/(ell+1);gf[:,:d]/=d
            hp=H@(P@(gf-gr)).ravel();ho=H@((np.eye(d)-P)@(gf-gr)).ravel()
            ap=fp-rp;ao=full-ridge-ap
            parts.append([ridge,ap,ao,hp,ho,ap-hp,ao-ho])
        a=np.array(parts);a-=a.mean(0)
        S=np.einsum('rij,rkj->ik',a,a)/((len(a)-1)*a.shape[-1])
        saved=read(OUT/"analysis"/f"b6r6_n{n}.json")["pools"][b]
        np.testing.assert_allclose(S[:3,:3].sum(),saved["E1"],atol=1e-10)
        by.append(S)
    covs.append(by)
S=np.array(covs)
names=['Ridge variance','Task-span difference variance','Orthogonal difference variance','2 cov(ridge, span)','2 cov(ridge, orthogonal)','2 cov(span, orthogonal)','Full E1']
V=np.stack([S[:,:,0,0],S[:,:,1,1],S[:,:,2,2],2*S[:,:,0,1],2*S[:,:,0,2],2*S[:,:,1,2],S[:,:,:3,:3].sum((2,3))],axis=-1)
np.testing.assert_allclose(V[:,:,:6].sum(-1),V[:,:,6])
out=ROOT/"results/tables"/RUN
np.savez(out/"valley_projection_covariance.npz",covariance=S,components=['ridge','difference_span','difference_orthogonal','H_difference_span','H_difference_orthogonal','extra_span','extra_orthogonal'],tau=np.array(ns)/900,pool=np.arange(6))
v=np.diff(V,axis=0)
for j in range(7):
    print(names[j],np.round(V[:,:,j].mean(1),4),[(round(a.mean(),4),np.round(pool_bootstrap(a),4).tolist(),int((a>0).sum())) for a in v[:,:,j]])
for k,i,j in [('span',3,5),('orthogonal',4,6)]:
    a=np.stack([S[:,:,i,i],S[:,:,j,j],2*S[:,:,i,j]],axis=-1);print(k,'internal',a.mean(1).round(3))
fig,axs=plt.subplots(1,2,figsize=(12.2,5.3),sharey=True,layout='constrained')
for i,(ax,title) in enumerate(zip(axs,['1.00 → 1.05','1.05 → 1.10'])):
    for b in range(6):
        ax.scatter(v[i,b],np.arange(7)+(b-2.5)*.065,s=18,color=plt.cm.tab10(b),alpha=.75,label=f'Pool {b}')
    for j in range(7):
        a=v[i,:,j];m=a.mean();lo,hi=pool_bootstrap(a)
        ax.errorbar(m,j,xerr=[[m-lo],[hi-m]],fmt='D',ms=5,color='black',capsize=3)
    ax.set_title(title);ax.axvline(0,color='0.55',lw=.8);ax.set_xlabel('Paired change in IDG variance contribution')
axs[0].set_yticks(np.arange(7),names);axs[0].invert_yaxis()
axs[1].legend(ncol=3,fontsize=8,loc='lower right')
fig.suptitle('Full KQV: six paired pools · diamonds = mean and 95% pool bootstrap')
fig.savefig(ROOT/'results/figures'/RUN/'valley_paired_projection.png',dpi=180)
