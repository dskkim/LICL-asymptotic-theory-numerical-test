from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[5]/"results"/"spectra"/"hessian"
root.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((root/"mode_counts.csv").open()))
fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
for key,ax,label in zip(["mse_zero","mse_negative","objective_negative"],axes,["Mass at the penalty shift","Below the penalty shift","Negative objective curvature"]):
    for model,title in [("ridge","Reduced linear attention"),("qfirst","Theory-full KQV"),("affine","Affine KQV")]:
        x=sorted({float(row["tau"]) for row in rows})
        vals=[[100*int(row[key])/int(row["p"]) for row in rows if row["model"]==model and float(row["tau"])==t] for t in x]
        avg=np.array([np.mean(v) if v else np.nan for v in vals])
        ax.plot(x,avg,"o-",ms=3,label=title)
        print(key,model,[(t,round(v,3)) for t,v in zip(x,avg) if t in (.5,1.,1.05,1.1)])
    for t in (.5,1.):ax.axvline(t,ls="--",lw=.7,c="grey")
    ax.set(title=label,xlabel="Sample complexity τ",ylabel="Fraction of modes (%)")
axes[0].legend(fontsize=8)
fig.savefig(root/"mass.png",dpi=160)
