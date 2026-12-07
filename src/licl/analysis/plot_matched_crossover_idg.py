"""Merge the certified dense crossover measurements with the original IDG plot."""
from pathlib import Path as _Path
import sys as _sys
_project = _Path(__file__).resolve().parents[3]
_sys.path[:0] = [str(_project / "src"), str(_project / "scripts")]
import csv
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "src"))
from licl.analysis.evaluation.ensemble import pool_bootstrap
from licl.analysis.theory.vectorized import curve_array

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

tables = root / "results/tables"
old = tables / "ell9810_combined"
interpolation = "--interpolation" in sys.argv
new = tables / ("ell9810_interpolation_dense_b6r6_v1" if interpolation else "ell9810_crossover_dense_b6r6_v1")
figs = root / "results/figures/ell9810_combined"
rows = read(old / ("idg_matched_dense_final.csv" if interpolation else "idg_matched_3x3.csv"))
models = {"affine_full": ("Affine full KQV", "#186cb4"), "theory_full": ("Full KQV without bias/readout", "#c05a13"), "reduced_linear_attention": ("Reduced linear attention", "#218249")}
milestones = new / "milestones.json"
complete = set(json.loads(milestones.read_text())["completed_n"]) if milestones.exists() else set()
if not complete and not interpolation:
    sys.exit(0)
expected = {"reduced_linear_attention","theory_full"} if interpolation else set(models)
for n in sorted(complete):
    added = [r for r in read(new / "summary.csv") if r["split"] == "idg" and int(r["n"]) == n]
    assert len(added) == len(expected) and {r["model"] for r in added} == expected
    for r in added:
        assert int(r["B"]) == int(r["R"]) == 6
        rows.append({k: r[k] if k in r else {"source":"B6R6", "cohort":"matched interpolation" if interpolation else "matched crossover", "bars":"95% pool bootstrap"}[k] for k in rows[0]})
assert len({(r["model"], r["n"]) for r in rows}) == len(rows)
rows.sort(key=lambda r: (r["model"], int(r["n"])))
suffix = "dense_final" if complete == {405,495} else "dense_partial"
if interpolation:
    suffix = "interpolation_" + ("_".join(str(n) for n in sorted(complete)) or "pending")
name = "idg_matched_" + suffix
save(old / (name + ".csv"), rows)
pool_rows = read(old / "per_pool.csv") + (read(new / "per_pool.csv") if complete else [])
diffs = []
for m in models:
    def pools(n):
        return {int(r["pool"]): float(r["E1_unbiased"]) for r in pool_rows if r["model"] == m and int(r["n"]) == n and r["split"] == "idg" and int(r["R"]) == 6}
    pairs = [(900,855),(900,945),(945,855)] if interpolation else [(405,360),(450,405),(495,450),(540,495)]
    for left, right in pairs:
        if interpolation and not ({left,right}-{900}).issubset(complete):
            continue
        a,b = pools(left),pools(right)
        if set(a) != set(range(6)) or set(b) != set(a): continue
        delta = [a[i]-b[i] for i in sorted(a)]
        lo,hi = pool_bootstrap(delta)
        diffs.append(dict(model=m,tau_a=left/900,tau_b=right/900,mean_difference=np.mean(delta),low=lo,high=hi,positive_pools=int(np.sum(np.asarray(delta)>0)),pool_differences=json.dumps(delta)))
if diffs:
    save(old / (name + "_contrasts.csv"), diffs)
if interpolation:
    report = ["# Interpolation peak comparison", "",
              "동일한 여섯 task pool 안에서 R=6으로 보정한 IDG E1의 차이를 계산했습니다. "
              "95% 구간은 pool을 단위로 10,000회 짝지어 재표집한 탐색적 구간입니다.", ""]
    for model in ("theory_full", "reduced_linear_attention"):
        report.append("## " + models[model][0])
        report.append("")
        compared = {900} | complete
        above = {n: set() for n in compared}
        for d in diffs:
            if d["model"] != model:
                continue
            a, b = (round(d[k]*900) for k in ("tau_a","tau_b"))
            if d["low"] > 0:
                above[a].add(b)
            elif d["high"] < 0:
                above[b].add(a)
            report.append(f'- {a/900:.2f} − {b/900:.2f}: {d["mean_difference"]:+.4f} '
                          f'(95% 구간 [{d["low"]:+.4f}, {d["high"]:+.4f}], 양의 차이 {d["positive_pools"]}/6 pools)')
        winners = [n for n in compared if above[n] == compared - {n}]
        if len(compared) == 1:
            conclusion = "τ=0.95 및 1.05의 6×6 수렴 결과를 기다리고 있습니다."
        elif len(compared) < 3:
            conclusion = "나머지 지점이 완료되면 세 지점 사이의 최대를 평가합니다."
        elif winners:
            conclusion = f"측정한 세 지점 중 τ={winners[0]/900:.2f}가 나머지 두 곳보다 높았습니다."
        else:
            conclusion = "여섯 pool의 대응 차이로는 세 지점 중 단일 최대 위치를 구별하기 어렵습니다."
        report.extend(["", conclusion, ""])
    (old / (name + "_report.md")).write_text("\n".join(report), encoding="utf-8")
c = json.loads((root / "configs/ell9810_b4r4.json").read_text())
t = np.linspace(.3,1.4,1101)
theory = curve_array(t,c["lambda_theory"],c["gamma"],c["kappa"],c["sigma"])["idg_E1"]
fig,(ax,zoom) = plt.subplots(1,2,figsize=(12,5.3),gridspec_kw={"width_ratios":[1.6,1]},layout="constrained")
for panel,xmin,xmax in [(ax,.3,1.4),(zoom,.895,1.105) if interpolation else (zoom,.395,.605)]:
    sel=(t>=xmin)&(t<=xmax)
    panel.plot(t[sel], theory[sel], "k--", lw=1.4,label="Asymptotic theory")
    for m,(label,color) in models.items():
        pts=[r for r in rows if r["model"]==m and xmin<=float(r["tau"])<=xmax]
        panel.plot([float(r["tau"]) for r in pts],[float(r["E1"]) for r in pts],color=color,lw=1.4,label=label)
        for r in pts:
            y=float(r["E1"])
            panel.errorbar(float(r["tau"]),y,yerr=[[y-float(r["CI_low"])],[float(r["CI_high"])-y]],fmt={3:"D",4:"o",6:"s"}[int(r["B"])],color=color,ms=4,capsize=2.8)
    panel.axvline(1 if interpolation and panel is zoom else .5,color=".7",ls=":",zorder=0)
    panel.set_xlabel(r"Sample complexity $\tau=n/d^2$")
    panel.grid(axis="y",alpha=.2)
ax.axvline(1,color=".7",ls=":",zorder=0)
ax.set_ylabel(r"IDG fluctuation error $E_1$ (variance corrected)")
ax.set_title("Full sample-complexity range")
ax.legend(fontsize=9)
zoom.set_title("Interpolation region" if interpolation else "Crossover region")
zoom.set_xticks([.9,.95,1,1.05,1.1] if interpolation else [.4,.45,.5,.55,.6])
fig.supxlabel("Squares: 6 x 6; circles: 4 x 4 (95% pool bootstrap).   Diamonds: matched 3 x 3 (observed pool range).",fontsize=9)
for ext in ("png","pdf"):
    fig.savefig(figs / (name+"."+ext),dpi=180)
if interpolation:
    import shutil
    latest = "idg_interpolation_latest"
    for directory, extension in [(figs, ".png"), (old, "_report.md"), (old, ".csv")]:
        dest = directory / (latest + extension)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        shutil.copyfile(directory / (name + extension), tmp)
        tmp.replace(dest)
plt.close(fig)
print(name,sorted(complete))
