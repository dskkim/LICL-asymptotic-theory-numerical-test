"""Offline CPU sweep. From project root: .venv/Scripts/python scripts/sweep_long48.py
Re-run after interruption to resume from the last complete per-model checkpoint.
Use --plot-only to regenerate the PNGs and tables without training.
"""
import os, sys, json, time, csv, argparse, traceback, hashlib
from pathlib import Path
os.environ["JAX_PLATFORMS"]="cpu"
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from softmax_icl.config import ExperimentConfig, Seeds
from softmax_icl.data import array_hash
from softmax_icl.long_data import make_splits
from softmax_icl.evaluation import evaluate
from softmax_icl.provenance import environment_record

GRID=[10,25,40,48,50,55,70,85,95,100,104,108]
PILOT=[25,50,100,108]
RUN=ROOT/"runs/cpu_long4500_v1"
FIG=ROOT/"results/figures"
TAB=ROOT/"results/tables"
KEY="cpu_long4500"
def jsonout(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)
def job(t,b,r):
    return RUN/f"tau{t:03}_pool{b}_data{r}"
def result(t,b,r,step): return job(t,b,r)/f"pred_{step}.npz"
def cfg(t,b,r):
    return ExperimentConfig(d=30,k=15,tau=t/100,alpha=150,sigma=.1,
        seeds=Seeds(pool=101+b,dataset=100000+1000*b+8*t+r,init=301,minibatch=401,
                    validation=501+b,icl=601+b,idg=701+b),
        train_updates=32000,batch_size=16,eval_contexts=512,eval_batch_size=32,
        eval_every=16000,learning_rate=.001)
def summarize(step, taus, pools, reps, tag):
    rows=[]
    for t in sorted(taus):
        if not all(result(t,b,r,step).exists() for b in range(pools) for r in range(reps)):
            continue
        for b in range(pools):
            rec=[]
            for r in range(reps):
                with np.load(result(t,b,r,step)) as f: rec.append(dict(f))
            for s in ("icl","idg"):
                y=rec[0][s+"_y"].astype(float)
                assert all(np.array_equal(o[s+"_y"],y) and o[s+"_hash"]==rec[0][s+"_hash"] for o in rec)
                preds=np.stack([o[s] for o in rec]).astype(float)
                eq=np.mean((preds-y)**2); e0=np.mean((preds.mean(axis=0)-y)**2)
                e1=np.mean(preds.var(axis=0,ddof=0))
                np.testing.assert_allclose(eq,e0+e1,atol=1e-10,rtol=1e-10)
                rows.append(dict(tau=t/100,n=9*t,pool=b,R=reps,M=len(y),step=step,split=s,
                    train=np.mean([o["train"] for o in rec]),validation=np.mean([o["validation"] for o in rec]),
                    EQ=eq,E0=e0,E1=e1,E1_unbiased=e1*reps/(reps-1)))
    if not rows: return
    name=f"{KEY}_{tag}_{step}"
    tmp=TAB/(name+".tmp")
    with tmp.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(TAB/(name+".csv"))
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),layout="constrained")
    for ax,field,title in zip(axes,("EQ","E1"),("Test MSE","Dataset fluctuation (E1)")):
        for s,color in (("icl","#136579"),("idg","#af501d")):
            rr=[i for i in rows if i["split"]==s]
            xs=sorted({i["tau"] for i in rr})
            for b in range(pools):
                if pools>1: ax.plot(xs,[i[field] for i in rr if i["pool"]==b],color=color,alpha=.30,lw=.9)
            ax.plot(xs,[np.mean([i[field] for i in rr if i["tau"]==x]) for x in xs],"-o",color=color,label=s.upper(),ms=4)
        ax.axvline(.5,c="0.65",ls=":",lw=1);ax.axvline(1,c="0.65",ls=":",lw=1)
        ax.set(xlabel="Normalized sample count  τ = n/d²",ylabel=field,title=title,xlim=(0,1.1))
        ax.set_ylim(bottom=0);ax.grid(axis="y",alpha=.2);ax.legend(frameon=False)
    fig.suptitle(f"{'Preliminary  |  ' if tag=='preview' else ''}One-block softmax  ·  {step:,} updates\n"
                 f"d=30   κ=0.5   ℓ=4500   σ=0.1   |   {pools} pool(s) × {reps} datasets per point",fontsize=13)
    tmp=FIG/(name+".tmp")
    fig.savefig(tmp,format="png",dpi=165);plt.close(fig);tmp.replace(FIG/(name+".png"))
def main():
    import jax
    import jax.numpy as jnp
    import optax
    from flax import serialization
    from flax.training.train_state import TrainState
    from softmax_icl.model import make_model
    from softmax_icl.query_only import apply as fast_apply
    from datetime import datetime,timezone
    import msvcrt
    lock=(RUN/"worker.lock").open("a+b")
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    env=environment_record(ROOT)
    file=RUN/"environment.json"
    if file.exists():
        old=json.loads(file.read_text(encoding="utf8"))
        assert old["source_sha256"]==env["source_sha256"] and old["versions"]==env["versions"],"Source/environment changed: use a new run ID"
    else: jsonout(file,env)
    model=make_model(30)
    clockfile=RUN/"deadline.json"
    if clockfile.exists(): deadline=json.loads(clockfile.read_text())["unix_deadline"]
    else:
        deadline=time.time()+47*3600
        jsonout(clockfile,dict(unix_deadline=deadline,note="Do not start another model after 47h"))
    c=cfg(100,0,0)
    params=model.init(jax.random.PRNGKey(c.seeds.init),jnp.zeros((1,121,31)))["params"]
    tx=optax.adamw(c.learning_rate,b1=c.beta1,b2=c.beta2,eps=c.eps,eps_root=c.eps_root,weight_decay=c.weight_decay)
    template=TrainState.create(apply_fn=model.apply,params=params,tx=tx)
    @jax.jit
    def stepfn(state,x,y):
        def loss(p): return jnp.mean((fast_apply(p,x)-y)**2)
        v,g=jax.value_and_grad(loss)(state.params)
        return state.apply_gradients(grads=g),v
    @jax.jit
    def forward(p,x): return fast_apply(p,x)
    def status(**kw): jsonout(RUN/"status.json",dict(utc=datetime.now(timezone.utc).isoformat(),**kw))
    def run(t,b,r,end):
        if result(t,b,r,end).exists(): return
        if time.time()>deadline:
            for cp in (16000,32000):summarize(cp,GRID,2,8,"ensemble")
            status(state="time_limit",completed=len(list(RUN.glob("*/pred_32000.npz"))),total=192)
            raise SystemExit(0)
        c=cfg(t,b,r);folder=job(t,b,r);folder.mkdir(exist_ok=True)
        pool,s=make_splits(c); train=s["train"]
        meta=folder/"config.json"
        if not meta.exists():jsonout(meta,dict(config=c.resolved(),pool_hash=array_hash(pool),hashes={k:v.fingerprint() for k,v in s.items()}))
        rng=np.random.default_rng(c.seeds.minibatch); state=template;start=0
        for cp in (16000,1000):
            if cp<end and result(t,b,r,cp).exists():
                state=serialization.from_bytes(template,(folder/f"state_{cp}.bin").read_bytes())
                rng.bit_generator.state=json.loads((folder/f"rng_{cp}.json").read_text());start=cp;break
        status(state="running",tau=t/100,pool=b,dataset=r,start=start,target=end,
               completed=len(list(RUN.glob("*/pred_32000.npz"))),total=192)
        for i in range(start+1,end+1):
            ids=rng.choice(c.n,16,replace=False)
            state,v=stepfn(state,train.tokens[ids],train.targets[ids])
            if i%100==0 and not np.isfinite(float(v)):raise ValueError("nonfinite training loss")
            if i not in (16000,end):continue
            pred=lambda x:forward(state.params,x)
            values={k:evaluate(pred,s[k],32)[0]["mse"] for k in ("train","validation")}
            for k in ("idg","icl"):
                _,values[k]=evaluate(pred,s[k],32)
                values[k+"_y"]=s[k].targets;values[k+"_hash"]=s[k].fingerprint()
            (folder/f"state_{i}.bin").write_bytes(serialization.to_bytes(state))
            jsonout(folder/f"rng_{i}.json",rng.bit_generator.state)
            out=result(t,b,r,i);tmp=out.with_suffix(".tmp")
            with tmp.open("wb") as f: np.savez_compressed(f,**values)
            tmp.replace(out)
            print(f"tau={t/100} pool={b} dataset={r} updates={i} train={values['train']:.5g} validation={values['validation']:.5g}",flush=True)
    # Representative budget checks use the same jobs as the ensemble.
    for t in PILOT:run(t,0,0,32000)
    pilot=[]
    for t in PILOT:
        for cp in (16000,32000):
            with np.load(result(t,0,0,cp)) as f: pilot.append(dict(tau=t/100,step=cp,train=float(f["train"]),validation=float(f["validation"])))
    jsonout(RUN/"pilot_budget.json",pilot)
    # Cover the full grid at 16k first; then resume every state at 32k.
    for target in (16000,32000):
        for t in GRID:
            for b in range(2):
                for r in range(8):run(t,b,r,target)
            for cp in (16000,32000):summarize(cp,GRID,2,8,"ensemble")
    status(state="complete",completed=192,total=192)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--plot-only",action="store_true");a=parser.parse_args()
    for path in (RUN,FIG,TAB): path.mkdir(parents=True,exist_ok=True)
    if a.plot_only:
        summarize(1000,PILOT,1,2,"preview")
        for cp in (16000,32000):summarize(cp,GRID,2,8,"ensemble")
    else:
        try: main()
        except Exception:
            jsonout(RUN/"failure.json",{"state":"failed","error":traceback.format_exc()})
            raise

