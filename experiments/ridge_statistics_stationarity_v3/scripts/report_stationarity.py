"""Report verified stationary endpoints; never label single-model errors E1."""
import json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'runs/ridge_statistics_stationarity_v3/B'
TAB=ROOT/'results/tables/ridge_statistics_stationarity_v3'
FIG=ROOT/'results/figures/ridge_statistics_stationarity_v3'
SOURCES=['varpro_full_n450_seed301','varpro_both_n450_seed301','projected_full_n630_seed301','varpro_full_n630_seed302','varpro_both_n630_seed301','projected_full_n900_seed301','projected_both_n900_seed301']
def main():
 rows=[]
 fig,axs=plt.subplots(1,3,figsize=(15,4.5))
 for name in SOURCES:
  p=RUN/name
  if not (p/'status.json').exists():continue
  s=json.loads((p/'status.json').read_text());h=json.loads((p/'history.json').read_text())
  row={k:s.get(k) for k in ['n','variant','seed','converged','state','objective','train_mse','penalty','gradient_norm','gradient_relative_to_penalty','icl_EQ','idg_EQ']};row['source']=name;rows.append(row)
  label=f"n={s['n']} {s['variant']} seed{s['seed']}"+(' [not converged]' if not s['converged'] else '')
  xx=[v['iteration'] for v in h]
  axs[0].semilogy(xx,[v['objective'] for v in h],label=label)
  axs[1].semilogy(xx,[max(v['gradient_relative_to_penalty'],1e-16) for v in h])
  drift=[max(v.get('icl_prediction_change_RMS',0),v.get('idg_prediction_change_RMS',0)) for v in h]
  axs[2].semilogy([x for x,y in zip(xx,drift) if y>0],[y for y in drift if y>0])
 with (TAB/'B_stationary_endpoints.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 for ax,title in zip(axs,['Factor-L2 objective','Gradient / (lambda * parameter norm)','Prediction RMS drift (ICL/IDG max)']):ax.set_title(title);ax.set_xlabel('Accepted optimizer iterations (method-specific)');ax.grid(alpha=.25)
 axs[1].axhline(1e-3,color='k',ls=':');axs[2].axhline(1e-5,color='k',ls=':');axs[0].legend(fontsize=7)
 fig.suptitle('Actual K,Q,V factors; MSE + (1e-6/2) ||theta||^2; single dataset per n')
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(FIG/f'B_convergence.{ext}',dpi=180)
 print('Saved',len(rows),'endpoint diagnostics')
if __name__=='__main__':main()
