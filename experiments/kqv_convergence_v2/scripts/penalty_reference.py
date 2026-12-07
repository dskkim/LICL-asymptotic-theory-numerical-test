"""Evaluate both penalty forms on the same existing RLA reference; no training."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,csv
from pathlib import Path
root=Path(__file__).resolve().parents[3];rows=[];d=30;ell=3270;lam=3e-5;lnn=1e-6;scale=np.r_[np.full(d,d),1]*np.sqrt(d)/ell
for n in [450,630,900]:
 for b in range(2):
  for r in range(4):
   with np.load(root/f'runs/full_linear_reduced_diagnostic/n{n}_pool{b}_data{r}.npz') as z:g=z['Gamma'].reshape(d,d+1)
   A=g*scale;u,s,vt=np.linalg.svd(A,full_matrices=False);N=s.sum();p=2*lnn*np.sqrt(N);pr=lam/d*np.sum(g*g);gp=(lnn/np.sqrt(N))*(u@vt)*scale;gr=2*lam/d*g;cos=np.sum(gp*gr)/(np.linalg.norm(gp)*np.linalg.norm(gr))
   rows.append(dict(n=n,tau=n/900,pool=b,dataset=r,reduced_linear_attention_penalty=pr,minimum_factor_L2_penalty=p,penalty_ratio=p/pr,RLA_gradient_cosine=cos,RLA_gradient_norm_ratio=np.linalg.norm(gp)/np.linalg.norm(gr),minimum_singular_value_A=s[-1],maximum_singular_value_A=s[0]))
p=root/'results/tables/kqv_convergence_v2/penalty_at_same_RLA.csv'
with p.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for n in [450,630,900]:
 rr=[r for r in rows if r['n']==n];print(n,{k:float(np.mean([r[k] for r in rr])) for k in ['penalty_ratio','RLA_gradient_cosine','RLA_gradient_norm_ratio']})