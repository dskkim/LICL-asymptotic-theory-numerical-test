"""Stage-one 4x4 full-KQV runs from an explicit reduced initial condition."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import csv
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from replicate_interpolation import ROOT,Study,lock,read,save_json,decomposition,pool_bootstrap
from licl.model.bias_free import full_grad
from licl.runtime.storage import save_npz,fingerprint

MODEL="theory_full"
def reference(n,b,r):
    run="ell9810_b4r4_v1"
    if n in (405,495):run="ell9810_crossover_dense_b6r6_v1"
    if n in (855,945):run="ell9810_interpolation_dense_b6r6_v1"
    if (n,b,r)==(1260,3,4):run="ell9810_tau14_newrealization_v1"
    return ROOT/"runs"/run

def ids(n,b):
    return [0,2,3,4] if (n,b)==(1260,3) else range(4)

class InitializedStudy(Study):
    def inputs(self,n,b,r):
        folder=reference(n,b,r);key=self.key(n,b,r)
        a=read(folder/MODEL/key/"accepted.json")
        z=self.load(folder/"data"/(key+".npz"))
        ev={s:self.load(folder/"data"/f"eval_pool{b}_{s}.npz") for s in ("idg","icl")}
        for data,h in [(z,a["train_hash"])]+[(e,a["eval_hashes"][s]) for s,e in ev.items()]:
            assert fingerprint([data[k] for k in ("G","q","y")])==str(data["hash"])==h
        return z,ev

    def prepare(self,n,b,r):
        key=self.key(n,b,r);folder=self.run/MODEL/key
        baseline=folder/"baseline/latest.npz"
        if baseline.exists():return
        z,ev=self.inputs(n,b,r)
        opt,x=self.setup(MODEL,z)
        orig=opt.evaluate(x)
        Q,K,v=(a.copy() for a in orig[2:5])
        v[:-1]=0
        if self.c["joint_zero"]:K[-1]=0
        m=len(v)
        def unpack(y):return y[:m*m].reshape(m,m),y[m*m:2*m*m].reshape(m,m),y[-m:]
        def objective(y):return full_grad(*unpack(y),opt.G,opt.q,opt.y,opt.c,opt.lam)
        start=np.r_[Q.ravel(),K.ravel(),v]
        f0,g0=objective(start)
        assert np.count_nonzero(v[:-1])==0 and np.isfinite(f0)
        if self.c["joint_zero"]:assert not np.any((Q@K.T)[:-1,-1])
        folder.mkdir(parents=True,exist_ok=True)
        save_npz(folder/"initial_factors.npz",Q=Q,K=K,value=v,train_hash=z["hash"],config_hash=self.hash)
        steps=[]
        def trace(y):
            q,k,val=unpack(y)
            steps.append(dict(objective=float(objective(y)[0]),vx_mean=float(np.mean(abs(val[:-1]))),m21_mean=float(np.mean(abs((q@k.T)[:-1,-1])))))
        res=minimize(objective,start,method="L-BFGS-B",jac=True,callback=trace,options=dict(maxiter=25,ftol=1e-15,gtol=1e-10,maxls=40))
        assert steps and res.fun<=f0 and np.all(np.isfinite(res.x))
        q,k,val=unpack(res.x)
        continued=np.r_[q.ravel(),k.ravel()]
        projection=opt.evaluate(continued)
        assert projection[0]<=res.fun+1e-10
        save_json(folder/"initial_trajectory.json",dict(initial_objective=f0,v22_initial=float(v[-1]),initial_vx_mean=0.,initial_m21_mean=float(np.mean(abs((Q@K.T)[:-1,-1]))),initial_vx_gradient_norm=float(np.linalg.norm(g0[-m:-1])),joint_updates=steps,after_projection=float(projection[0])))
        save_npz(baseline,x=continued,config_hash=self.hash,train_hash=z["hash"])

def report(st):
    rows=[]
    for n in sorted(st.c["ns"]):
        by_pool=[]
        for b in range(4):
            preds=[[],[]]
            for r in ids(n,b):
                key=st.key(n,b,r)
                p=st.run/MODEL/key/"accepted.json"
                if not p.exists():break
                ref=reference(n,b,r);new=read(p);old=read(ref/MODEL/key/"accepted.json")
                assert old["certified"] and new["certified"] and old["train_hash"]==new["train_hash"] and old["eval_hashes"]==new["eval_hashes"]
                for pred,rec in zip(preds,(new,old)):
                    with np.load(rec["predictions"]) as f:
                        assert str(f["idg_hash"])==new["eval_hashes"]["idg"]
                        pred.append(f["idg"])
            if len(preds[0])==4:
                with np.load(ref/"data"/f"eval_pool{b}_idg.npz") as ev:
                    assert str(ev["hash"])==new["eval_hashes"]["idg"]
                    by_pool.append([decomposition(l,ev["y"])["E1_unbiased"] for l in preds])
        if len(by_pool)==4:
            a=np.array(by_pool);delta=a[:,0]-a[:,1]
            rows.append(dict(tau=n/900,new=float(a[:,0].mean()),control=float(a[:,1].mean()),new_ci=pool_bootstrap(a[:,0]).tolist(),control_ci=pool_bootstrap(a[:,1]).tolist(),paired_ci=pool_bootstrap(delta).tolist(),per_pool=by_pool))
    save_json(st.run/"stage1_summary.json",rows)
    if rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4.6),layout="constrained")
        for k,label in [("control","Original initialization"),("new","Reduced initialization")]:
            v=np.array([x[k] for x in rows]);ci=np.array([x[k+"_ci"] for x in rows])
            ax.errorbar([x["tau"] for x in rows],v,yerr=[v-ci[:,0],ci[:,1]-v],fmt="o-",capsize=3,label=label)
        ax.set(xlabel="Sample complexity (tau)",ylabel="IDG E1 (R corrected)",title="Theory-full KQV: matched 4 x 4 ensembles")
        ax.legend();dest=ROOT/"results/figures"/st.c["run_id"];dest.mkdir(parents=True,exist_ok=True)
        fig.savefig(dest/"stage1.png",dpi=175);plt.close(fig)

def main(st):
    with lock(st.run/"worker.lock",False):
        for recovery in (False,True):
            near = [900, 945, 990, 855]
            jobs = [(n,b) for b in range(4) for n in near]
            jobs += [(n,b) for n in st.c["ns"] if n not in near for b in range(4)]
            for n,b in jobs:
                    for r in ids(n,b):
                        key=st.key(n,b,r);folder=st.run/MODEL/key
                        marker=folder/("recovery_done.json" if recovery else "first_pass.json")
                        if (folder/"accepted.json").exists() or marker.exists():continue
                        st.write_status("running",job=key,recovery=recovery)
                        t=time.monotonic();st.prepare(n,b,r)
                        if not (folder/"budget.json").exists():save_json(folder/"budget.json",dict(active_seconds_used=time.monotonic()-t))
                        used=read(folder/"budget.json")["active_seconds_used"]
                        left=st.c["recovery_cap_seconds"]-used
                        if left>1:
                            result=st.job(MODEL,n,b,r,left if recovery else min(left,st.c["first_pass_seconds"]))
                            save_json(marker,dict(certified=result["certified"]))
                    report(st)
        count=len(list((st.run/MODEL).glob("*/accepted.json")))
        st.write_status("complete" if count==len(st.c["ns"])*16 else "needs_diagnosis",accepted=count)
if __name__=="__main__":
    st=InitializedStudy(ROOT,ROOT/"configs"/"ell9810_reduced_init_b4r4_v1.json")
    try:main(st)
    except Exception:save_json(st.run/"failure.json",dict(traceback=traceback.format_exc()));raise

