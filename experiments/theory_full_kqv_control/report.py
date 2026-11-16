from pathlib import Path
import json,csv,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'runs/theory_full_kqv_control_v1'
TAB=ROOT/'results/tables/theory_full_kqv_control_v1';FIG=ROOT/'results/figures/theory_full_kqv_control_v1'
TAB.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
r=json.loads((RUN/'result.json').read_text());h=json.loads((RUN/'history.json').read_text())
for name in ['config.json','result.json','validation.json']:shutil.copy2(RUN/name,TAB/name)
with (TAB/'comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=r['comparison'][0]);w.writeheader();w.writerows(r['comparison'])
fig,ax=plt.subplots(1,3,figsize=(13,4))
ax[0].semilogy([x['seconds'] for x in h],[x['train_mse'] for x in h]);ax[0].set(xlabel='Continuation time (s)',ylabel='Training MSE')
ax[1].semilogy([x['seconds'] for x in h],[x['gradient_relative'] for x in h]);ax[1].axhline(1e-3,color='k',ls='--');ax[1].set(xlabel='Continuation time (s)',ylabel='Relative gradient')
for sp in ['icl','idg']:ax[2].plot([x['seconds'] for x in h],[x[sp+'_MSE'] for x in h],label=sp.upper())
ax[2].legend();ax[2].set(xlabel='Continuation time (s)',ylabel='Test MSE (single dataset)')
fig.suptitle('Bias-free theory KQV pilot, tau=0.7; certified='+str(r['certified']))
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(FIG/('pilot.'+ext),dpi=160)
