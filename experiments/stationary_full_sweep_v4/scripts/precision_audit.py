"""Sensitivity of complete-pool E1 to available more precise endpoints."""
from pathlib import Path
import json,csv,numpy as np
ROOT=Path(__file__).resolve().parents[3];RUN=ROOT/'runs/stationary_full_sweep_v4';TAB=ROOT/'results/tables/stationary_full_sweep_v4'
import argparse
_parser=argparse.ArgumentParser()
_parser.add_argument('--output-dir',type=Path,default=TAB)
TAB=_parser.parse_args().output_dir
TAB.mkdir(parents=True,exist_ok=True)

def obj(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf-8')
records={}
for p in (RUN/'jobs').glob('*/accepted.json'):
 a=obj(p)
 if a['seed']==301 and a['pool']<2 and a['dataset']<4:records[(a['n'],a['pool'],a['dataset'])]=a
rows=[];individual=[]
for (n,b,r),a in records.items():
 src=Path(a['source']);basegrad=obj(src/'status.json')['gradient_relative_to_penalty'];z=np.load(src/'predictions.npz')
 for j in range(2):
  p=src/f'trust_perturb{j}/latest.npz';st=src/f'trust_perturb{j}/status.json'
  if p.exists() and st.exists() and obj(st)['gradient_relative_to_penalty']<basegrad:
   zz=np.load(p)
   for sp in ['icl','idg']:individual.append(dict(n=n,pool=b,dataset=r,perturbation=j,split=sp,prediction_RMS=float(np.sqrt(np.mean((zz[sp]-z[sp])**2))),baseline_gradient=basegrad,refined_gradient=obj(st)['gradient_relative_to_penalty']))
for n,b in sorted({(n,b) for n,b,r in records}):
 if not all((n,b,r) in records for r in range(4)):continue
 for sp in ['icl','idg']:
  preds=[np.load(Path(records[n,b,r]['source'])/'predictions.npz')[sp].astype(float) for r in range(4)];f=np.stack(preds);base=float(np.mean(np.var(f,axis=0,ddof=1)))
  for j in range(2):
   refined=[];count=0
   for r in range(4):
    src=Path(records[n,b,r]['source']);p=src/f'trust_perturb{j}/latest.npz';st=src/f'trust_perturb{j}/status.json'
    if p.exists() and st.exists() and obj(st)['gradient_relative_to_penalty']<obj(src/'status.json')['gradient_relative_to_penalty']:
     refined.append(np.load(p)[sp].astype(float));count+=1
    else:refined.append(preds[r])
   ff=np.stack(refined);e=float(np.mean(np.var(ff,axis=0,ddof=1)));delta=e-base
   rows.append(dict(n=n,tau=n/900,pool=b,split=sp,perturbation=j,R=4,refined_models=count,E1=base,E1_refined=e,absolute_change=abs(delta),relative_change=abs(delta)/max(abs(base),1e-12),small_on_available_substitution=abs(delta)<1e-3 and (base<1e-3 or abs(delta)/base<.01),full_refinement_available=count==4))
if rows:
 with (TAB/'precision_sensitivity.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
save(TAB/'precision_audit.json',dict(main_accepted=len(records),individual_prediction_checks=individual,complete_pool_sensitivity=rows,criteria={'abs_E1_change':1e-3,'relative_E1_change':.01},scope='Sensitivity under available lower-gradient perturbation endpoints only. Unrefined models stay fixed; zero changes without refined endpoints are not evidence of precision. No population CI or peak claim.'))
print('precision audit:',len(records),'models;',len(individual),'individual checks;',sum(x['refined_models']>0 for x in rows),'sensitivity rows with refinements')
