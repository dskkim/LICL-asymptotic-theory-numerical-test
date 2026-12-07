"""Reuse old direct RLA solutions on exactly the C datasets/contexts."""
from feature_components import *
import csv
TAB=ROOT/'results/tables/ridge_statistics_stationarity_v3';CR=NEW.parent/'C'
def report():
 rows=[];diff=[]
 for b in [0,1]:
  rr=[r for r in range(4) if all((CR/f'n630_pool{b}_data{r}_{v}.json').exists() for v in ['both','no_bias','value_x_zero','full'])]
  if len(rr)<2:continue
  pp={s:[] for s in ['icl','idg']};train=[]
  for r in rr:
   t=FullTask(630,b,r,'full');ref=ROOT/'runs/full_linear_reduced_diagnostic'/f'n630_pool{b}_data{r}.npz';z=load(ref);assert str(z['train_hash'])==t.hash;rla_weights=z['Gamma'].ravel();train.append(float(np.mean((H(dict(G=t.G,q=t.q))@rla_weights-t.y)**2)))
   for sp,(G,q,y,h) in t.ev.items():
    f=H(dict(G=G,q=q))@rla_weights;pp[sp].append(f)
    for variant in ['both','full']:
     marker=json.loads((CR/f'n630_pool{b}_data{r}_{variant}.json').read_text());zz=load(Path(marker['source'])/'predictions.npz');assert str(zz[sp+'_hash'])==h;diff.append(dict(pool=b,dataset=r,variant=variant,split=sp,prediction_RMS_to_reduced_linear_attention=float(np.sqrt(np.mean((zz[sp]-f)**2)))))
  for sp in pp:
   f=np.stack(pp[sp]);y=t.ev[sp][2];avg=f.mean(axis=0);eq=float(np.mean((f-y)**2));e0=float(np.mean((avg-y)**2));e1=float(np.mean((f-avg)**2));assert abs(eq-e0-e1)<1e-9;rows.append(dict(pool=b,R=len(rr),split=sp,tau=.7,lambda_Gamma=3e-5,train_mse=float(np.mean(train)),EQ=eq,E0=e0,E1=e1,E1_unbiased=e1*len(rr)/(len(rr)-1)))
 for name,data in [('C_RLA_reference.csv',rows),('C_prediction_difference_to_RLA.csv',diff)]:
  if data:
   with (TAB/name).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
 print('Existing RLA reference reported without refitting',len(rows))
if __name__=='__main__':report()
