"""Same-data historical full factor-L2 ensemble; no new training."""
from feature_components import *
import csv
TAB=ROOT/'results/tables/ridge_statistics_stationarity_v3'
def report():
 rows=[]
 for b in [0,1]:
  for step in [128000,256000,512000,1100000]:
   pp={s:[] for s in ['icl','idg']};train=[];grad=[];pen=[]
   for r in range(4):
    t=FullTask(630,b,r,'full');z=load(ROOT/'runs/full_linear_weak_l2_1e6_v1'/f'n630_pool{b}_data{r}'/f'pred_{step}.npz');assert str(z['train_hash'])==t.hash;train.append(float(z['train_mse']));grad.append(float(z['gradient_norm']));pen.append(float(z['penalty']))
    for sp in pp:assert str(z[sp+'_hash'])==t.ev[sp][3];pp[sp].append(z[sp].astype(float))
   for sp in pp:
    f=np.stack(pp[sp]);y=t.ev[sp][2];avg=f.mean(axis=0);eq=float(np.mean((f-y)**2));e0=float(np.mean((avg-y)**2));e1=float(np.mean((f-avg)**2));assert abs(eq-e0-e1)<1e-9;rows.append(dict(pool=b,R=4,tau=.7,step=step,split=sp,train_mse=float(np.mean(train)),mean_gradient_norm=float(np.mean(grad)),max_gradient_norm=float(np.max(grad)),mean_penalty=float(np.mean(pen)),EQ=eq,E0=e0,E1=e1,E1_unbiased=e1*4/3))
 with (TAB/'C_historical_factor_L2.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('Historical full factor-L2: pool/step/split rows, same data/eval hashes; nonstationary',len(rows))
if __name__=='__main__':report()
