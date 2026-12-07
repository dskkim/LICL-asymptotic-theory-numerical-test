import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = Path(__file__).resolve().parents[5]/"results"/"spectra"/"curvature"
out.mkdir(parents=True,exist_ok=True)
gn=out.parent/"gauss_newton"
rows=list(csv.DictReader((gn/"gap_by_pool.csv").open()))
meta=list(csv.DictReader((out.parent/"hessian/mode_counts.csv").open()))
z=np.load(gn/"positive_spectra.npz")
models=["ridge","qfirst","affine"]
colors=["#1968a4","#b34c10","#14735b"]
titles=["Reduced linear attention","Theory-full KQV (Q-first)","Affine full KQV"]
ts=sorted({float(a["tau"]) for a in rows})
data={}; summary=[]; saved={}
for a in rows:
    m=a["model"];n=int(a["n"]);b=int(a["pool"]);p=int(a["p"]);t=n/900
    match,=[q for q in meta if all(q[k]==a[k] for k in ("model","n","pool","dataset","p"))]
    eta=float(match["shift"]);key=f"{m}_{n}_{b}"
    s=z[key]
    jac=np.r_[s,np.zeros(p-len(s))]+eta
    r=np.zeros(p) if m=="ridge" else np.load(out/(key+".npy"))
    assert len(r)==p and abs(r.sum())<1e-12
    saved["jac_"+key]=jac;saved["res_"+key]=r
    data[m,t,b]=(jac,r,eta)
    tol=p*np.finfo(float).eps*max(abs(r))
    summary.append(dict(model=m,tau=t,pool=b,dataset=a["dataset"],eta=eta,p=p,at_shift=1-len(s)/p,first_above=eta+min(s),
        residual_min=r.min()/eta,residual_max=r.max()/eta,negative=np.mean(r< -tol),zero=np.mean(abs(r)<=tol),
        near_minus_one=np.mean(abs(r/eta+1)<.01),near_plus_one=np.mean(abs(r/eta-1)<.01),
        scaling_distance=min(abs(r/eta+models.index(m)+1)) if m!="ridge" else 0))
np.savez_compressed(out/"components.npz",**saved)
with (out/"summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
def style(ax,m):
    ax.set_xticks(ts,labels=[f"{v:.2f}" for v in ts],rotation=60,fontsize=8)
    ax.set_xlim(.27,1.43)
    for v in [.5,1]:ax.axvline(v,ls=":",color=".35",lw=.9,zorder=0)
    if m=="affine":
        for v in [.95,1.05]:ax.axvspan(v-.018,v+.018,color=".91",zorder=-2)
    ax.grid(axis="y",alpha=.16)
    ax.set_xlabel("Sample complexity τ")
for part in [0,1]:
    start=part
    fig,axes=plt.subplots(2+part,3-start,figsize=(15 if part==0 else 12,11 if part else 7.7),layout="constrained",sharey="row",height_ratios=[1.6,1.2,1] if part else [1.65,1])
    for j in range(start,3):
        m=models[j];top,bot=axes[0,j-start],axes[-1,j-start]
        for ax in [top,bot]:style(ax,m)
        top.set_title(titles[j],fontsize=14)
        if part==0:
            top.set_yscale("log");bot.set_ylim(-.03,1)
        else:
            top.set_yscale("symlog",linthresh=1.1)
            mid=axes[1,j-start]
            style(mid,m)
            mid.set_ylim(-3.25,3.25)
            mid.set_yticks(range(-3,4))
            top.axhline(0,color=".5",lw=.6)
            for v in (-1,1):top.axhline(v,color=".5",ls="--",lw=.7)
            bot.set_ylim(0,1)
        for (model,t,b),(jac,r,eta) in data.items():
            if model!=m:continue
            vals=r/eta if part else jac
            xs=t+(b-1.5)*.007+np.random.default_rng(int(t*900)+b).uniform(-.003,.003,len(vals))
            if part:mid.scatter(xs,vals,s=1.8,alpha=.33,linewidths=0,color=colors[j])
            top.scatter(xs,vals,s=2,alpha=.38,linewidths=0,color=colors[j])
        for k,lbl,col in ([("at_shift","At ridge shift",colors[j])] if not part else [("near_minus_one","Within 0.01η of −η","#2766a7"),("near_plus_one","Within 0.01η of +η","#c44713"),("zero","Numerical zero","#414141")]):
            groups=[[v[k] for v in summary if v["model"]==m and v["tau"]==t] for t in ts]
            avg=[np.mean(g) if g else np.nan for g in groups]
            bot.plot(ts,avg,"o-",color=col,ms=4,label=lbl)
        if part:bot.legend(fontsize=8,ncol=1,loc="upper right")
    axes[0,0].set_ylabel("Residual eigenvalue / η" if part else "Eigenvalue (log scale)")
    if part:axes[1,0].set_ylabel("Residual eigenvalue / η  ·  zoom")
    axes[-1,0].set_ylabel("Fraction of modes" if part else "Fraction at ridge shift")
    fig.suptitle(("Nonlinear curvature · signed spectrum   |   η = 10⁻⁶" if part else "Jacobian curvature + ridge · full spectrum")+"   |   κ = 0.5, ℓ = 9810",fontsize=16)
    fig.savefig(out/("residual.png" if part else "jacobian.png"),dpi=160)
    plt.close(fig)
for m in models:
    rec=[a for a in summary if a["model"]==m]
    print(m,len(rec),max(a["scaling_distance"] for a in rec),min(a["residual_min"] for a in rec),max(a["residual_max"] for a in rec))
    for t in [.5,1,1.05,1.1,1.2]:
        group=[a for a in rec if a["tau"]==t]
        if group:print(t,np.round([np.mean([a[k] for a in group]) for k in ("at_shift","near_minus_one","near_plus_one","zero","residual_min","residual_max")],4))

