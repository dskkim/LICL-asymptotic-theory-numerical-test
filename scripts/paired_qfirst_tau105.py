"""Paired tau=1.05 comparison with the same stationary solver and certificates."""
from train_reduced_init import (
    ROOT, MODEL, InitializedStudy, full_grad, lock, np, read, save_json, save_npz, time,
)
from contextlib import ExitStack

N = 945
BASE = "ell9810_reduced_init_b4r4_v1"
Q_FIRST = "ell9810_reduced_init_qfirst_105_v1"


class QFirst(InitializedStudy):
    def prepare(self, n, b, r):
        folder = self.run / MODEL / self.key(n,b,r)
        checkpoint = folder / "baseline/latest.npz"
        if checkpoint.exists():
            return
        z, _ = self.inputs(n,b,r)
        opt, x = self.setup(MODEL,z)
        Q,K,v = [a.copy() for a in opt.evaluate(x)[2:5]]
        v[:-1] = 0
        save_npz(folder/"initial_factors.npz", Q=Q,K=K,value=v,train_hash=z["hash"],config_hash=self.hash)
        D = (opt.c * opt.q[:,:,None] * ((opt.G @ v) @ K)[:,None,:]).reshape(n,-1)
        gram = D.T @ D
        gram.flat[::gram.shape[0]+1] += n*opt.lam/2
        solved = np.linalg.solve(gram,D.T @ opt.y).reshape(Q.shape)
        args = (K,v,opt.G,opt.q,opt.y,opt.c,opt.lam)
        initial,_ = full_grad(Q,*args)
        obj,grad = full_grad(solved,*args)
        assert obj <= initial and np.linalg.norm(grad[:Q.size]) < 1e-10
        save_json(folder/"q_first.json",dict(initial=initial,objective=obj,q_gradient=float(np.linalg.norm(grad[:Q.size])),vx_gradient=float(np.linalg.norm(grad[-len(v):-1]))))
        save_npz(checkpoint,x=np.r_[solved.ravel(),K.ravel()],train_hash=z["hash"],config_hash=self.hash)


def compare(studies):
    rows = []
    for b in range(4):
        pool = []
        for r in range(4):
            dirs = [s.run/MODEL/s.key(N,b,r) for s in studies]
            if not all((d/"accepted.json").exists() for d in dirs):
                continue
            a,c = [read(d/"accepted.json") for d in dirs]
            assert a["certified"] and c["certified"] and a["train_hash"]==c["train_hash"] and a["eval_hashes"]==c["eval_hashes"]
            with np.load(dirs[0]/"initial_factors.npz") as h, np.load(dirs[1]/"initial_factors.npz") as j:
                for k in ("Q","K","value"):
                    np.testing.assert_array_equal(h[k],j[k])
            row = dict(pool=b,dataset=r,objective=[a["objective"],c["objective"]],train_mse=[a["train_mse"],c["train_mse"]])
            with np.load(a["predictions"]) as h,np.load(c["predictions"]) as j:
                for split in ("idg","icl"):
                    row[split+"_rms"] = float(np.mean((h[split]-j[split])**2)**0.5)
                pool.append([h["idg"].copy(),j["idg"].copy()])
            rows.append(row)
        if len(pool)==4:
            for row in rows[-4:]:
                row["pool_idg_E1_corrected"] = np.var(pool,axis=0,ddof=1).mean(axis=1).tolist()
    save_json(studies[1].run/"paired.json",rows)


def main():
    import json
    base = InitializedStudy(ROOT,ROOT/"configs"/(BASE+".json"))
    cfg = dict(base.c,run_id=Q_FIRST,ns=[N],reuse="Identical reduced initialization; exact conditional Q first, then common stationary solver.")
    path = ROOT/"configs"/(Q_FIRST+".json")
    if not path.exists():
        save_json(path,cfg)
    assert read(path)==cfg
    studies = [base,QFirst(ROOT,path)]
    with ExitStack() as locks:
        for s in studies:
            locks.enter_context(lock(s.run/"worker.lock",False))
        for recovery in (False,True):
            for b in range(4):
                for r in range(4):
                    for s in studies:
                        folder=s.run/MODEL/s.key(N,b,r)
                        marker=folder/("recovery_done.json" if recovery else "first_pass.json")
                        if (folder/"accepted.json").exists() or marker.exists():
                            continue
                        s.write_status("running_tau105",job=folder.name,recovery=recovery)
                        start=time.monotonic()
                        s.prepare(N,b,r)
                        path=folder/"budget.json"
                        if not path.exists():
                            save_json(path,dict(active_seconds_used=time.monotonic()-start))
                        left=s.c["recovery_cap_seconds"]-read(path)["active_seconds_used"]
                        if left>1:
                            a=s.job(MODEL,N,b,r,left if recovery else min(left,s.c["first_pass_seconds"]))
                            save_json(marker,dict(certified=a["certified"]))
                    compare(studies)
        for s in studies:
            s.write_status("tau105_finished",accepted=len(list((s.run/MODEL).glob("n945_*/accepted.json"))))
if __name__=="__main__":
    main()
