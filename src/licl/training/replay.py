"""Replay one measured model/tau/pool from seeds, in an isolated directory."""
from pathlib import Path
import argparse
import csv
import json
import shutil
from licl.runtime.locking import lock
from licl.runtime.storage import save_json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
from licl.training.study import BIAS_FREE_MODEL as MODEL

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

from licl.training.study import Study
from licl.analysis.evaluation.ensemble import decomposition

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["reduced_linear_attention","bias_free","affine_full"],required=True)
    parser.add_argument("--tau",type=float,required=True)
    parser.add_argument("--pool",type=int,default=0)
    parser.add_argument("--plan",action="store_true",help="Show dataset IDs and recorded E1 without training")
    args=parser.parse_args()
    public=ROOT/"data"
    with (public/"pools.csv").open() as f:
        row=next((r for r in csv.DictReader(f) if (r["model"],float(r["tau"]),int(r["pool"]))==(args.model,args.tau,args.pool)),None)
    if row is None:parser.error("Choose a model, tau and pool listed in pools.csv")
    datasets=json.loads(row["dataset_ids"])
    print(f"{args.model}, tau={args.tau}, pool={args.pool}, datasets={datasets}, recorded E1={row['E1_pool']}",flush=True)
    if args.plan:return
    n=round(900*args.tau)
    run_model=MODEL if args.model=="bias_free" else args.model
    run=ROOT/"runs"/"public_replay"/f"{run_model}_n{n}_pool{args.pool}"
    run.mkdir(parents=True,exist_ok=True)
    config=read(ROOT/"configs/research.json")
    config.update(run_id=str(run.relative_to(ROOT/"runs")),joint_zero=False)
    with lock(run/"worker.lock",False):
        filename=run/"replay_config.json"
        if not filename.exists():save_json(filename,config)
        st=Study(ROOT,filename)
        if args.model=="affine_full":
            init=public/"affine_init301.npz"
            target=run/"initialization_affine.npz"
            if not target.exists():shutil.copyfile(init,target)
            assert target.read_bytes()==init.read_bytes()
        model=MODEL if args.model=="bias_free" else args.model
        predictions=[]
        for r in datasets:
            directory=run/model/st.key(n,args.pool,r)
            while not (directory/"accepted.json").exists():
                spent=read(directory/"budget.json")["active_seconds_used"] if (directory/"budget.json").exists() else 0
                left=config["recovery_cap_seconds"]-spent
                if left<5 or (run/"PAUSE_REQUESTED").exists():
                    raise SystemExit(f"Unfinished; inspect {directory}")
                st.job(model,n,args.pool,r,min(config["first_pass_seconds"] if spent==0 else 1500,left))
            rec=read(directory/"accepted.json")
            _,ev=st.inputs(n,args.pool,r)
            path=directory/"predictions.npz" if model=="reduced_linear_attention" else Path(rec["predictions"])
            with np.load(path) as z:
                assert rec["certified"] and str(z["idg_hash"])==str(ev["idg"]["hash"])
                predictions.append(z["idg"].astype(float))
        metrics=decomposition(predictions,ev["idg"]["y"])
        save_json(run/"pool_result.json",metrics)
        print(f"retrained E1={metrics['E1_unbiased']:.9g}, reference={row['E1_pool']}")
if __name__=="__main__":main()
