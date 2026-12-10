"""Notebook-facing serial sweep for the d=30 LICL experiment (Windows)."""
import csv
import hashlib
import itertools
import json
import math
import shutil
import time
from pathlib import Path

from licl.training.replay import ROOT, MODEL, Study, read, save_json, lock, np
from licl.model.reduced_linear_attention import features_from_gram, ridge, ridge_cholesky
from licl.runtime.storage import save_npz
from licl.analysis.theory.vectorized import curve_array

LABELS = {"reduced_linear_attention":"Reduced linear attention",
          "bias_free":"Bias-free full KQV", "affine_full":"Affine full KQV"}
POLICIES = {"auto":("L-BFGS-B","trust-krylov","damped-newton"),
            "lbfgs":("L-BFGS-B",), "newton":("damped-newton",), "krylov":("trust-krylov",)}
PUBLIC = ROOT/"data"

def job_path(st, model, n, b, r):
    return st.run/(MODEL if model=="bias_free" else model)/st.key(n,b,r)

def configure(taus, B, R, models=tuple(LABELS), direct="auto", optimizer="auto",
              evaluation_M=4096, model_hours=2., profile="research"):
    for value, name, lower in ((B,"B",1),(R,"R",2),(evaluation_M,"evaluation_M",1)):
        if isinstance(value,bool) or not isinstance(value,int) or value<lower:
            raise ValueError(f"{name} must be an integer >= {lower}")
    if not models or len(set(models))!=len(models) or not set(models)<=LABELS.keys():
        raise ValueError("Unknown, empty or duplicate model selection")
    if direct not in ("auto","svd","cholesky") or optimizer not in POLICIES:
        raise ValueError("Unknown solver")
    if not math.isfinite(model_hours) or model_hours<=0 or profile not in ("research","demo"):
        raise ValueError("Invalid budget or profile")
    ns=[round(float(t)*900) for t in taus]
    if not ns or min(ns)<1 or len(ns)!=len(set(ns)):
        raise ValueError("Use distinct tau values that round to distinct positive n")
    if 2100000+10000*(B-1)+100*max(ns)+R-1>=2**32:
        raise ValueError("Seed outside uint32 range")
    if R>100 and any(100*(j-i)<R for i,j in zip(sorted(ns),sorted(ns)[1:])):
        raise ValueError("These grid dimensions collide under the study's dataset seed convention")
    cfg=read(ROOT/"configs/research.json")
    if profile=="demo":
        cfg.update(ell=48,affine_scale=49/np.sqrt(30),bias_free_scale=49/48,lambda_nn=.01)
    cfg.update(evaluation_M=evaluation_M,joint_zero=False,policy=optimizer,direct=direct,
               profile=profile,recovery_cap_seconds=model_hours*3600)
    if "bias_free" in models:
        cfg["bias_free_solver"]=MODEL
    ident=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12]
    directory=ROOT/"runs/notebook_sweeps"/ident
    directory.mkdir(parents=True,exist_ok=True)
    cfg['run_id']=str(directory.relative_to(ROOT/'runs'))
    with lock(directory/'config.lock'):
        config_path=directory/'notebook_config.json'
        if config_path.exists():assert read(config_path)==cfg
        else:save_json(config_path,cfg)
        st=Study(ROOT,config_path)
        init=directory/'initialization_affine.npz'
        if not init.exists():shutil.copyfile(PUBLIC/'affine_init301.npz',init)
    st.fit_methods=POLICIES[optimizer]
    return st, sorted(ns),B,R,tuple(models)

def estimate(plan):
    st,ns,B,R,models=plan
    with (PUBLIC/'training_times.csv').open() as f:records=list(csv.DictReader(f))
    if "bias_free" in models:
        print("Bias-free timing references use the historical conditional-v algorithm.")
    total=0.
    for model,n in itertools.product(models,ns):
        row=min((r for r in records if r['model']==model),key=lambda r:abs(int(r['n'])-n))
        jobs=[job_path(st,model,n,b,r) for b,r in itertools.product(range(B),range(R))]
        missing=sum(not (p/'accepted.json').exists() for p in jobs)
        h=missing*float(row['mean_seconds'])/3600
        total+=h
        print(f"{LABELS[model]:25} tau={n/900:.5g}  n={n}  remaining={missing}/{B*R}  "
              f"reference n={row['n']} ({row['certified_count']} fits), {h:.3f} h")
    print(f"Serial historical reference: {total:.3f} h. Includes completed-fit costs only; "
          "direct-fit times exclude data generation. Evaluation, difficult fits, hardware and policy can change runtime.")
    if st.c['profile']=='demo':print("Demo uses shorter contexts and stronger factor L2; research timings are for comparison only.")
    # Measure compressed-context generation at the configured context length.
    # Train and evaluation caches are shared among models in the same plan.
    from licl.training.data.cache import generate
    absent_train=sum(n for n,b,r in itertools.product(ns,range(B),range(R))
                     if not (st.run/'data'/f'n{n}_pool{b}_data{r}.npz').exists())
    absent_eval=sum(st.c['evaluation_M'] for b,s in itertools.product(range(B),('idg','icl'))
                    if not (st.run/'data'/f'eval_pool{b}_{s}.npz').exists())
    overhead=0.
    if total and (absent_train or absent_eval):
        pool=np.random.default_rng(11001).normal(size=(st.c['k'],st.c['d']))
        start=time.perf_counter()
        generate(16,901,pool,st.c)
        per_context=(time.perf_counter()-start)/16
        overhead=(absent_train+absent_eval)*per_context/3600
        print(f"Local 16-context benchmark: {per_context:.5f} s/context; "
              f"uncached data generation ~{overhead:.3f} h.")
    print(f"Planning allowance (serial fits + uncached contexts): {total+overhead:.3f} h. "
          "Some historical full-fit budgets also include data preparation.")
    return total+overhead

def solve_direct(st,n,b,r):
    z,ev=st.inputs(n,b,r)
    d,ell,lam=(st.c[k] for k in ('d','ell','lambda_theory'))
    H=features_from_gram(z,d,ell);y=z['y'].astype(float)
    mode=st.c['direct']
    methods=['cholesky','svd'] if mode=='auto' else [mode]
    start=time.monotonic()
    for method in methods:
        try:
            weights=(ridge if method=='svd' else ridge_cholesky)(H,y,d,lam)
            residual=np.linalg.norm(H.T@(H@weights-y)+len(y)*lam/d*weights)/max(1e-12,np.linalg.norm(H.T@y))
            if not np.isfinite(residual) or residual>=1e-8:raise ArithmeticError(f"Normal residual {residual}")
            break
        except (ArithmeticError,np.linalg.LinAlgError):
            if method==methods[-1]:raise
    path=job_path(st,'reduced_linear_attention',n,b,r)
    pp={s:features_from_gram(data,d,ell)@weights for s,data in ev.items()}
    save_npz(path/'predictions.npz',**pp,rla_weights=weights,train_hash=z['hash'],
             **{s+'_hash':v['hash'] for s,v in ev.items()})
    save_json(path/'accepted.json',dict(**st.meta(n,b,r,z,ev),certified=True,method=method,
              seconds=time.monotonic()-start,normal_residual=float(residual)))

def fit_one(st,model,n,b,r):
    path=job_path(st,model,n,b,r)
    if (path/'accepted.json').exists():return True
    if model=='reduced_linear_attention':
        solve_direct(st,n,b,r)
        return True
    while not (path/'accepted.json').exists():
        used=read(path/'budget.json')['active_seconds_used'] if (path/'budget.json').exists() else 0
        left=st.c['recovery_cap_seconds']-used
        if left<=1 or (st.run/'PAUSE_REQUESTED').exists():return False
        st.job(MODEL if model=='bias_free' else model,n,b,r,min(left,900 if used==0 else 1500))
    return True

def train(plan):
    st,ns,B,R,models=plan
    with lock(st.run/'worker.lock',False):
        for n,b,r,model in itertools.product(ns,range(B),range(R),models):
            if (st.run/'PAUSE_REQUESTED').exists():return
            passed=fit_one(st,model,n,b,r)
            print(f"n={n} pool={b} realization={r} {LABELS[model]}: "
                  f"{'certified' if passed else 'incomplete'}",flush=True)

def report(plan):
    import matplotlib.pyplot as plt
    st,ns,B,R,models=plan
    rows=[]
    for model,n in itertools.product(models,ns):
        pool_values=[]; certified=0
        for b in range(B):
            paths=[job_path(st,model,n,b,r) for r in range(R)]
            ready=[p for p in paths if (p/'accepted.json').exists()]
            certified+=len(ready)
            if len(ready)<R:continue
            pred=[];common=None
            for p in ready:
                rec=read(p/'accepted.json')
                pred_path=p/('predictions.npz' if model=='reduced_linear_attention' else 'baseline/predictions.npz')
                with np.load(pred_path) as z:
                    h=str(z['idg_hash'])
                    assert rec['certified'] and rec['config_hash']==st.hash and h==rec['eval_hashes']['idg'] and common in (None,h)
                    common=h;pred.append(z['idg'].astype(float))
            pool_values.append(float(np.var(pred,axis=0,ddof=1).mean()))
        row=dict(model=model,tau=n/900,n=n,B=B,R=R,certified=certified,E1=None,low=None,high=None)
        if len(pool_values)==B:
            v=np.asarray(pool_values);row['E1']=v.mean()
            if B>1:
                if B<=6: samples=v[np.array(list(itertools.product(range(B),repeat=B)))].mean(1)
                else:
                    rng=np.random.default_rng(301)
                    samples=np.concatenate([v[rng.integers(B,size=(100,B))].mean(1) for _ in range(200)])
                row['low'],row['high']=np.quantile(samples,[.025,.975])
        rows.append(row)
    token=hashlib.sha256(repr((models,ns,B,R)).encode()).hexdigest()[:10]
    output=st.run/'reports'/token
    output.mkdir(parents=True,exist_ok=True)
    with (output/'idg.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for model in models:
        rr=[r for r in rows if r['model']==model and r['E1'] is not None]
        if rr:
            y=np.array([r['E1'] for r in rr])
            bars=None if B==1 else [y-np.array([r['low'] for r in rr]),np.array([r['high'] for r in rr])-y]
            ax.errorbar([r['tau'] for r in rr],y,yerr=bars,fmt='o-',capsize=3,label=LABELS[model])
    if st.c['profile']=='research':
        t=np.linspace(ns[0]/900,ns[-1]/900,301)
        ax.plot(t,curve_array(t,st.c['lambda_theory'],st.c['gamma'],.5,.3)['idg_E1'],'k--',label='Asymptotic theory')
    ax.set(xlabel=r'Sample complexity $\tau=n/d^2$',ylabel=r'IDG fluctuation error $E_1$',title=f"IDG fluctuation error   |   {st.c['profile']}, B={B}, R={R}")
    if ax.lines:ax.legend()
    fig.tight_layout();fig.savefig(output/'idg.png',dpi=200)
    print(output,flush=True)
    return fig,rows
