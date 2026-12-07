"""Audit reduced-model blocks in certified ell=9810 checkpoints, in row-token convention."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
import csv
import json
import os
from pathlib import Path
import sys
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/"src"))
from licl.model.affine import unpack_full
from licl.training.study import Study
runs=root/"runs"
tab=root/"results/tables/reduction_blocks"
fig=root/"results/figures/reduction_blocks"
for p in (tab,fig):p.mkdir(parents=True,exist_ok=True)
def write(name,rows):
    with (tab/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def blocks(model,arrays):
    if model=="affine_full":
        q,k,v,r,b=unpack_full(arrays["full_parameters"])
        w=v@r
    else:
        q,k=arrays["Q"],arrays["K"]
        w=arrays["V"][-1]
    T=q@k.T
    core=np.r_[T[:30,:30].ravel(), w[30]]
    m=T[:30,30]
    vx=w[:30]
    retained=np.r_[core,m]
    extra=np.r_[T[31,:],T[:30,31],w[31],b] if model=="affine_full" else np.array([])
    ma=lambda x:np.mean(np.abs(x))
    if model=="affine_full":
        raw=v[:30].ravel()
        raw_keep=np.r_[q[:30].ravel(),k[:31].ravel(),v[30],r]
        raw_plus=np.r_[raw,q[31],k[31],v[31],b]
    else:
        raw=w[:30]
        raw_keep=np.r_[q[:30].ravel(),k[:31].ravel(),w[30]]
        raw_plus=raw
    return dict(raw_factor=ma(raw)/ma(raw_keep),raw_affine_plus=ma(raw_plus)/ma(raw_keep),lu=ma(vx)/ma(retained),joint_zero=ma(np.r_[vx,m])/ma(core),
                extended=ma(np.r_[vx,extra])/ma(retained),
                value_only=ma(vx)/abs(w[30]),key_only=ma(m)/ma(T[:30,:30]),
                abs_vx=ma(vx),abs_m21=ma(m),abs_retained=ma(retained))
metrics=[]
def add(model,n,b,r,run,cohort):
    path=runs/run/model/f'n{n}_pool{b}_data{r}'/'accepted.json'
    rec=json.loads(path.read_text())
    assert rec['certified'] and (rec['n'],rec['pool'],rec['dataset'])==(n,b,r)
    cp=Path(rec['source'])/'latest.npz'
    with np.load(cp) as z:
        assert str(z['train_hash'])==rec['train_hash']
        vals=blocks(model,z)
    metrics.append(dict(cohort=cohort,model=model,n=n,tau=n/900,pool=b,dataset=r,**vals,checkpoint=str(cp)))
for row in csv.DictReader((root/'results/tables/ell9810_combined/idg_interpolation_latest.csv').open()):
    model=row['model']
    if model not in ('affine_full','theory_full'):continue
    n=int(row['n']);B=int(row['B']);R=int(row['R'])
    folder='ell9810_crossover_dense_b6r6_v1' if n in (405,495) else 'ell9810_interpolation_dense_b6r6_v1' if n in (855,945) else 'ell9810_peak_b6r6_v1' if B==6 else 'ell9810_b4r4_v1'
    ids=json.loads(row['cohort']) if B==3 else {b:range(R) for b in range(B)}
    for b,rs in ids.items():
        for r in rs:
            repl=(n,int(b),r)==(1260,3,1)
            add(model,n,int(b),4 if repl else r,'ell9810_tau14_newrealization_v1' if repl else folder,'original')
for n in [900,945,990]:
    for b in range(6):
        for r in range(6):
            add('theory_full',n,b,r,'ell9810_kqv_tau105_replica_v1' if n==945 else 'ell9810_kqv_flanks_replica_v1','independent')
write('per_model.csv',metrics)
summary=[]
keys=['lu','joint_zero','extended','value_only','key_only','raw_factor','raw_affine_plus']
for cohort,model,n in sorted({(r['cohort'],r['model'],r['n']) for r in metrics}):
    rows=[r for r in metrics if (r['cohort'],r['model'],r['n'])==(cohort,model,n)]
    pools=sorted({r['pool'] for r in rows})
    out=dict(cohort=cohort,model=model,tau=n/900,B=len(pools),models=len(rows))
    for k in keys:
        v=[np.mean([r[k] for r in rows if r['pool']==b]) for b in pools]
        out[k]=np.mean(v);out[k+'_min']=min(v);out[k+'_max']=max(v)
    summary.append(out)
write('summary.csv',summary)
f,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
for ax,k,title in zip(axs,['lu','joint_zero','extended'],['Lu reduction: value-input block','Joint-zero population assumption','Including affine-only coordinates']):
    for co,m,label,col,style in [('original','affine_full','Affine KQV','#2571a3','o-'),('original','theory_full','Theory-full KQV','#bf5915','s-'),('independent','theory_full','Independent KQV','#753f88','D--')]:
        rr=[r for r in summary if r['cohort']==co and r['model']==m]
        ts=[r['tau'] for r in rr];v=[r[k] for r in rr]
        ax.plot(ts,v,style,color=col,label=label,ms=4)
        ax.fill_between(ts,[r[k+'_min'] for r in rr],[r[k+'_max'] for r in rr],color=col,alpha=.10)
    ax.set(title=title,xlabel='Sample complexity (tau)',yscale='log');ax.grid(alpha=.2)
axs[0].set_ylabel('Ratio of mean absolute coefficients')
axs[0].legend(fontsize=8)
f.supxlabel('Bands show the range of pool means. Full-model factorizations and normalizations differ.',fontsize=9)
for ext in ('png','pdf'):f.savefig(fig/('relative_blocks.'+ext),dpi=175)
plt.close(f)
f,axs=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
for ax,k,title in zip(axs,["raw_factor","raw_affine_plus"],["Value-input factors","Value-input factors plus affine biases"]):
    for co,m,label,col,style in [("original","affine_full","Affine KQV","#2571a3","o-"),("original","theory_full","Theory-full KQV","#bf5915","s-"),("independent","theory_full","Independent KQV","#753f88","D--")]:
        rr=[r for r in summary if r["cohort"]==co and r["model"]==m]
        ts=[r["tau"] for r in rr]
        ax.plot(ts,[r[k] for r in rr],style,color=col,label=label,ms=4)
        ax.fill_between(ts,[r[k+"_min"] for r in rr],[r[k+"_max"] for r in rr],color=col,alpha=.12)
    ax.set(title=title,xlabel="Sample complexity (tau)",yscale="log");ax.grid(alpha=.2)
axs[0].set_ylabel("Mean absolute block / mean absolute retained factor")
axs[0].legend(fontsize=8)
f.supxlabel("Shading: range of pool means. Fixed and unobservable coordinates omitted from the denominator.",fontsize=9)
for ext in ("png","pdf"):f.savefig(fig/("raw_factors."+ext),dpi=175)
plt.close(f)
st=Study(root,root/'configs/ell9810_b4r4.json')
z=st.load(st.run/'data/n900_pool0_data0.npz')
init=[]
for m in ('theory_full','affine_full'):
    opt,x=st.setup(m,z);a=opt.evaluate(x)
    if m=='theory_full':
        Q,K,v=a[2:5];V=np.zeros((31,31));V[-1]=v;arr=dict(Q=Q,K=K,V=V)
    else:arr=dict(full_parameters=a[2])
    init.append(dict(model=m,stage='first_objective_n900_p0_r0',**blocks(m,arr)))
write('initial.csv',init);print(init)
print([(r['cohort'],r['model'],r['tau'],*[round(r[k],4) for k in keys]) for r in summary if r['tau'] in (1,1.05,1.1)])
