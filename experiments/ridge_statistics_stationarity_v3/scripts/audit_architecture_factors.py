"""Stationary-factor norm/gauge audit without updating a single parameter."""
from feature_components import *
import csv
TAB=ROOT/'results/tables/ridge_statistics_stationarity_v3';CR=NEW.parent/'C'
def audit():
 rows=[]
 for p in sorted(CR.glob('n630_pool*_data*_*.json')):
  m=json.loads(p.read_text());src=Path(m['source']);v=load(src/'latest.npz')['full_parameters'];s=json.loads((src/'status.json').read_text());assert s['converged'];Q,K,V,r,b=unpack_full(v);T=Q@K.T;w=V@r;lower=2*LNN*np.sqrt(np.linalg.svd(T,compute_uv=False).sum()*np.linalg.norm(w))+LNN/2*b*b;actual=LNN/2*(v@v)
  rows.append(dict(pool=m['pool'],dataset=m['dataset'],variant=m['variant'],Q_norm=float(np.linalg.norm(Q)),K_norm=float(np.linalg.norm(K)),V_norm=float(np.linalg.norm(V)),readout_norm=float(np.linalg.norm(r)),factor_penalty=actual,gauge_balanced_penalty=lower,relative_excess=(actual-lower)/actual,gradient_norm=s['gradient_norm'],gradient_relative_to_penalty=s['gradient_relative_to_penalty']))
 if rows:
  with (TAB/'C_factor_balance.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('Audited without updates',len(rows),'max excess',max((r['relative_excess'] for r in rows),default=0))
if __name__=='__main__':audit()
