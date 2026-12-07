from compute import *
from qfirst_pool_projection import OUT
from itertools import product
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
def rot_error(n,b,r):
    ck=folder(n,b,r)
    with np.load(datafile(n,b,r)) as z,np.load(ck/"baseline/latest.npz") as cp:
        u=z["q"][:,:31].astype(float);g=z["G"][:,:31,:31].astype(float)
        Q,K,v=cp["Q"],cp["K"],cp["V"][-1]
        c=C["bias_free_scale"]
        right=g@v
        res=c*np.sum((u@Q)*(right@K),axis=1)-z["y"]
        W=2*c/n*(u.T*res)@right/C["lambda_nn"]
        X=np.vstack([Q,K])
        residual=np.vstack([Q+W@K,K+W.T@Q])
        _,s,vt=np.linalg.svd(X,full_matrices=False)
        # For a skew generator L, ||X L|| >= sqrt(s[-2]^2+s[-1]^2) ||L||_F / sqrt(2).
        rank=min(30,int((s>1e-5*s[0]).sum()))
        dim=rank*(61-rank)//2
        return np.sqrt(2)*np.linalg.norm(residual,2)/s[rank-1],dim
rows=list(csv.DictReader((out.parent/"hessian/mode_counts.csv").open()))
rows=[a for a in rows if a["model"]!="ridge"]
ts=sorted({float(a["tau"]) for a in rows})
fig,axs=plt.subplots(2,2,figsize=(13,8),sharey="row",layout="constrained",height_ratios=[1.6,1])
stats=[]
for j,(m,title,col) in enumerate([("qfirst","Theory-full KQV · Q-first","#15689b"),("affine","Affine full KQV","#b34c10")]):
    top,bot=axs[:,j]
    top.set_title(title)
    for row in rows:
        if row["model"]!=m:continue
        n,b,r=[int(row[k]) for k in ("n","pool","dataset")]
        z=np.load(out/f"{m}_{n}_{b}_{r}.npz")
        a=z["vals"];g=z["gn"]
        rank=int((g>len(a)*np.finfo(float).eps*g.max()).sum())
        srank=int((g>(len(a)*np.finfo(float).eps)**2*g.max()).sum())
        stats.append([m,n/900,b,r,len(a),rank,srank,(abs(a+1)<.01).sum(),a.min(),a.max()])
        x=n/900+(b-1.5)*.007+np.random.default_rng(n+b).uniform(-.003,.003,len(a))
        top.scatter(x,a,s=1.7,alpha=.28,c=col,linewidths=0)
        bot.scatter(x,abs(a+1),s=1.5,alpha=.23,c=col,linewidths=0)
    for ax in [top,bot]:
        for t in [.5,1]:ax.axvline(t,ls=":",c=".4",lw=.8)
        if j:
            for t in [.95,1.05]:ax.axvspan(t-.018,t+.018,color=".9",zorder=-2)
        ax.set_xticks(ts,labels=[f"{t:.2f}" for t in ts],rotation=60,fontsize=8)
        ax.grid(axis="y",alpha=.22)
    bot.set_yscale("log")
    bot.axhline(.01,color="black",ls="--",lw=.75)
    bot.set_xlabel("Sample complexity τ")
    top.axhline(-1,color="black",ls="--",lw=.8)
    print(m,min(v[-2] for v in stats if v[0]==m),max(v[-1] for v in stats if v[0]==m),[v[5:8] for v in stats if v[0]==m and v[1]==1.4])
axs[0,0].set_ylabel("Eigenvalue a of A")
axs[1,0].set_ylabel("Distance to cancellation |1 + a|")
fig.suptitle("Relative nonlinear curvature   ·   κ = 0.5   ·   four pools, one dataset per pool")
fig.savefig(out/"A.png",dpi=165)
with (out/"ranks.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["model","tau","pool","dataset","params","gram_rank","svd_rank","near_minus_one","min","max"]);w.writerows(stats)
focus=[]
for n in (900,945,990):
    e=read(OUT/"analysis"/f"b6r6_n{n}.json")["pools"]
    for b in range(6):
        e1=next(row["E1"] for row in e if row["pool"]==b)
        for r in range(6):
            with np.load(out/f"qfirst_{n}_{b}_{r}.npz") as z:
                a=z["vals"]
            dist=np.sort(abs(1+a))
            err,d=rot_error(n,b,r)
            focus.append([n/900,b,r,e1,err,dist[d-1],dist[d],*(int((dist<t).sum())-d for t in (.001,.01,.05,.1)),int((a < -1.001).sum()),d,dist[465]])
with (out/"valley.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["tau","pool","dataset","E1_pool","rotation_error_bound","last_inside","first_outside","excess001","excess01","excess05","excess10","below_minus_1_001","rotation_dim","distance466_fixed"]);w.writerows(focus)
v=np.array(focus).reshape(3,6,6,-1)
print("max rot bound, dist465, below",v[:,:,:,4].max(),v[:,:,:,5].max(),v[:,:,:,11].sum())
print("mean",v.mean(axis=(1,2)))
print("median",np.median(v,axis=(1,2)))
fig,axs=plt.subplots(1,3,figsize=(12,4.3),layout="constrained")
for ax,k,label in zip(axs,[3,6,10],["IDG E₁","First |1 + a| after rotation count","Excess modes within 0.1 of −1"]):
    p=v[:,:,:,k].mean(axis=2)
    print(k,p)
    x=[1,1.05,1.10]
    for b in range(6):ax.plot(x,p[:,b],"o-",lw=1,alpha=.65,ms=4,color=plt.get_cmap("tab10")(b))
    ax.plot(x,p.mean(axis=1),"ko-",lw=2.4,label="Mean")
    ax.set(xticks=x,xticklabels=["1.00","1.05","1.10"],xlabel="τ",title=label)
    ax.grid(alpha=.18)
    ax.margins(x=.12)
fig.suptitle("Theory-full KQV  ·  same six pools (thin lines), six datasets per pool")
fig.savefig(out/"focus.png",dpi=170)

