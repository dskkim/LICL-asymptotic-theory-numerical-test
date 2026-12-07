"""Expand the two matched reduced-ridge points from six by six to eight by eight."""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import csv,json,sys,shutil
from pathlib import Path
import numpy as np
import psutil
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from licl.training.study import Study
from licl.runtime.locking import lock
from licl.runtime.storage import save_json
from licl.analysis.evaluation.ensemble import decomposition,pool_bootstrap

def main():
    psutil.Process().cpu_affinity([2,3])
    st=Study(root,root/"configs/ell9810_ridge_8x8.json")
    cfg=st.c
    sources={900:"ell9810_peak_b6r6_v1",945:"ell9810_interpolation_dense_b6r6_v1"}
    rows=[]
    with lock(st.run/"worker.lock",False):
        for b in range(8):
            for n,parent in sources.items():
                origin=root/"runs"/parent
                for k in ["idg","icl"]:
                    if b<6:
                        src=origin/"data"/f"eval_pool{b}_{k}.npz"
                        dst=st.run/"data"/src.name
                        dst.parent.mkdir(exist_ok=True)
                        if not dst.exists():shutil.copyfile(src,dst)
                        else:
                            with np.load(dst) as a,np.load(src) as z:assert str(a["hash"])==str(z["hash"])
                preds=[]
                for r in range(8):
                    key=st.key(n,b,r)
                    reused=b<6 and r<6
                    folder=(origin if reused else st.run)/"reduced_linear_attention"/key
                    if not reused:
                        st.write_status("running",job=key)
                        st.job("reduced_linear_attention",n,b,r,7200)
                    rec=json.loads((folder/"accepted.json").read_text())
                    assert (rec["n"],rec["pool"],rec["dataset"])==(n,b,r) and rec["certified"] and rec["normal_residual"]<1e-8
                    with np.load(folder/"predictions.npz") as z,np.load(st.run/"data"/f"eval_pool{b}_idg.npz") as ev:
                        assert str(z["train_hash"])==rec["train_hash"] and str(z["idg_hash"])==rec["eval_hashes"]["idg"]==str(ev["hash"])
                        preds.append(z["idg"])
                        y=ev["y"]
                rows.append(dict(n=n,pool=b,**decomposition(np.stack(preds),y)))
        vals={n:np.array([row["E1_unbiased"] for row in rows if row["n"]==n]) for n in sources}
        delta=vals[900]-vals[945]
        tab=root/"results/tables"/cfg["run_id"];tab.mkdir(parents=True,exist_ok=True)
        with (tab/"per_pool.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        res=dict(E1={n:v.mean() for n,v in vals.items()},delta=delta.tolist(),mean_difference=delta.mean(),CI95=pool_bootstrap(delta).tolist(),positive=int(sum(delta>0)),reused=72,new=56)
        save_json(tab/"matched_idg.json",res)
        st.write_status("complete",**res)
if __name__=="__main__":main()
