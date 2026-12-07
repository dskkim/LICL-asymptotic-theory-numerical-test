"""Complete-pool reports; never pool different tasks into one ensemble."""
from support import *
import support
support.LIMIT=float("inf");support.JOB_LIMIT=float("inf") # Reporting remains available after compute cutoff.
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from licl.analysis.theory.asymptotic import theory
TAB=ROOT/'results/tables/stationary_full_sweep_v4';FIG=ROOT/'results/figures/stationary_full_sweep_v4'

def stamp(fig):
 fig.tight_layout(rect=(0,.09,1,1));fig.text(.5,.015,'SVD variable projection / curvature correction; relative gradient <1e-3, prediction tolerance 1e-3 (strict verdict 1e-5 retained), objective change <1e-7.\nLocal stationarity only; B=2 descriptive. Raw checkpoints and coverage are retained.',ha='center',fontsize=7)

def write(name,rows):
 if not rows:return
 TAB.mkdir(parents=True,exist_ok=True)
 with (TAB/name).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def report():
 from archive_parameters import archive
 archive()
 FIG.mkdir(parents=True,exist_ok=True);rows=[];coverage=[];diag=[]
 for n in CFG['ns']:
  for b in range(CFG['target_B']):
   records=[]
   for r in range(CFG['target_R']):
    jd=RUN/'jobs'/f'n{n}_pool{b}_data{r}_seed301';p=jd/'accepted.json'
    if not p.exists():break
    records.append((jd,json.loads(p.read_text())))
   R=8 if len(records)==8 else 4 if len(records)>=4 else 0
   coverage.append(dict(n=n,tau=n/900,pool=b,accepted_prefix=len(records),reported_R=R,target_R=CFG['target_R']))
   if not R:continue
   for R in ([4,8] if len(records)==8 else [4]):
    t=Task(n,b,0,'full')
    for model in ['full','ridge']:
     arrays={sp:[] for sp in ['icl','idg']};mse=[]
     for jd,rec in records[:R]:
      z=load(Path(rec['source'])/'predictions.npz' if model=='full' else jd/'ridge.npz');assert str(z['train_hash'])==rec['train_hash']
      mse.append(rec['train_mse'] if model=='full' else float(z['train_mse']))
      if model=='full':diag.append({k:(rec.get(k) if k=='peak_rss_bytes' else rec[k]) for k in ['n','tau','pool','dataset','seed','reused','wall_seconds','gradient_relative_to_penalty','train_mse','objective','peak_rss_bytes']})
      for sp in arrays:assert str(z[sp+'_hash'])==t.ev[sp][3];arrays[sp].append(z[sp])
     for sp in arrays:
      f=np.stack(arrays[sp]);avg=f.mean(0);y=t.ev[sp][2];eq=float(np.mean((f-y)**2));e0=float(np.mean((avg-y)**2));e1=float(np.mean((f-avg)**2));assert abs(eq-e0-e1)<1e-8*max(1,eq)
      rows.append(dict(n=n,tau=n/900,pool=b,R=R,model=model,split=sp,train_mse=np.mean(mse),EQ=eq,E0=e0,E1=e1,E1_unbiased=e1*R/(R-1),E0_corrected=e0-e1/(R-1),identity_error=abs(eq-e0-e1)))
 diag=list({(x['n'],x['pool'],x['dataset']):x for x in diag}.values())
 write('per_pool.csv',rows);write('coverage.csv',coverage);write('diagnostics.csv',diag)
 summary=[];rng=np.random.default_rng(924817)
 for model in ['full','ridge']:
  for sp in ['idg','icl']:
   for n in CFG['ns']:
    rr=[x for x in rows if x['model']==model and x['split']==sp and x['n']==n]
    if not rr:continue
    # Report R4/R8 groups separately rather than uneven ensemble precision.
    for R in sorted(set(x['R'] for x in rr)):
     group=[x for x in rr if x['R']==R];vals=np.array([x['E1_unbiased'] for x in group]);B=len(vals);boot=vals[rng.integers(B,size=(20000,B))].mean(1);ci=np.quantile(boot,[.025,.975]) if B>=4 else [np.nan,np.nan]
     summary.append(dict(n=n,tau=n/900,model=model,split=sp,B=B,R=R,E1=float(vals.mean()),CI_low=ci[0],CI_high=ci[1],EQ=float(np.mean([x['EQ'] for x in group])),train_mse=float(np.mean([x['train_mse'] for x in group])),status='provisional complete-pool subset; coverage table includes missing jobs'))
 write('summary.csv',summary)
 # Prespecified simultaneous paired pool contrasts, only common complete pools.
 pairs=[(450,405),(450,495),(450,630),(900,855),(900,945),(900,630)];contrasts=[]
 for R in [4,8]:
  selected=[x for x in rows if x['model']=='full' and x['split']=='idg' and x['R']==R];common=[b for b in range(8) if all(any(x['pool']==b and x['n']==n for x in selected) for n in CFG['ns'])]
  if len(common)<4:continue
  a=np.array([[next(x['E1_unbiased'] for x in selected if x['pool']==b and x['n']==n) for n in CFG['ns']] for b in common]);delta=np.column_stack([a[:,CFG['ns'].index(l)]-a[:,CFG['ns'].index(r)] for l,r in pairs]);mean=delta.mean(0);se=delta.std(0,ddof=1)/np.sqrt(len(common));boot=delta[rng.integers(len(common),size=(50000,len(common)))].mean(1);q=np.quantile(np.max(np.abs((boot-mean)/np.maximum(se,1e-15)),axis=1),.95)
  for j,(l,r) in enumerate(pairs):contrasts.append(dict(left_tau=l/900,right_tau=r/900,B=len(common),R=R,difference=mean[j],simultaneous_low=mean[j]-q*se[j],simultaneous_high=mean[j]+q*se[j],maxT_critical=q))
 write('IDG_contrasts.csv',contrasts)
 paired=[]
 for R in [4,8]:
  for sp in ['idg','icl']:
   selected=[x for x in rows if x['split']==sp and x['R']==R]
   common=[b for b in range(8) if all(any(x['pool']==b and x['n']==n and x['model']==m for x in selected) for n in CFG['ns'] for m in ['full','ridge'])]
   if len(common)<4:continue
   delta=np.array([[next(x['E1_unbiased'] for x in selected if x['pool']==b and x['n']==n and x['model']=='full')-next(x['E1_unbiased'] for x in selected if x['pool']==b and x['n']==n and x['model']=='ridge') for n in CFG['ns']] for b in common]);mean=delta.mean(0);se=delta.std(0,ddof=1)/np.sqrt(len(common));boot=delta[rng.integers(len(common),size=(50000,len(common)))].mean(1);q=np.quantile(np.max(np.abs((boot-mean)/np.maximum(se,1e-15)),axis=1),.95)
   for j,n in enumerate(CFG['ns']):paired.append(dict(tau=n/900,split=sp,B=len(common),R=R,full_minus_ridge=mean[j],simultaneous_low=mean[j]-q*se[j],simultaneous_high=mean[j]+q*se[j],family='seven matched tau differences per split'))
 write('paired_full_minus_ridge.csv',paired)

 write('theory.csv',[dict(tau=float(x),**theory(float(x),3e-5,.01,.5,.3)) for x in np.linspace(.4,max(1.1,max(CFG['ns'])/900),500)])
 for sp in ['idg','icl']:
  fig,ax=plt.subplots(figsize=(8,5))
  for model in ['full','ridge']:
   for R in [4,8]:
    ss=[x for x in summary if x['model']==model and x['split']==sp and x['R']==R]
    if ss:ax.plot([x['tau'] for x in ss],[x['E1'] for x in ss],'o-',label=f'{model}, R={R}, B='+','.join(str(x['B']) for x in ss))
    for x in ss:
     vals=[r['E1_unbiased'] for r in rows if r['model']==model and r['split']==sp and r['R']==R and r['n']==x['n']]
     ax.scatter([x['tau']]*len(vals),vals,s=10,alpha=.25,color='grey')
     if np.isfinite(x['CI_low']):ax.vlines(x['tau'],x['CI_low'],x['CI_high'])
  grid=np.linspace(.4,max(1.1,max(CFG['ns'])/900),500);ax.plot(grid,[theory(x,CFG['lambda_theory'],CFG['gamma'],.5,CFG['sigma'])[sp+'_E1'] for x in grid],'k--',label='Asymptotic reduced linear attention')
  # Theory values follow the existing validated function convention.
  ax.axvline(.5,color='grey',ls=':');ax.axvline(1,color='grey',ls=':');ax.set(xlabel='tau = n/d^2',ylabel=f'E1 {sp.upper()} (R corrected)',title='Full factor L2=1e-6; reduced linear attention=3e-5\nOnly complete pool ensembles; partial coverage is provisional');ax.legend(fontsize=8);stamp(fig)
  for ext in ['png','pdf']:fig.savefig(FIG/f'Figure_{sp}.{ext}',dpi=160)
  plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(10,4))
 for sp in ['idg','icl']:
  for R in [4,8]:
   ss=[x for x in summary if x['model']=='full' and x['split']==sp and x['R']==R]
   if ss:
    axs[0].semilogy([x['tau'] for x in ss],[x['train_mse'] for x in ss],'o-',label=f'{sp} R{R}');axs[1].plot([x['tau'] for x in ss],[x['EQ'] for x in ss],'o-',label=f'{sp} R{R}')
 for ax,title in zip(axs,['Training MSE','Total test MSE EQ']):ax.set(xlabel='tau',title=title);ax.legend()
 stamp(fig)
 for ext in ['png','pdf']:fig.savefig(FIG/f'Figure_errors.{ext}',dpi=160)
 plt.close(fig)
 fig,axs=plt.subplots(1,3,figsize=(14,4))
 for p in sorted((RUN/'jobs').glob('*/accepted.json')):
  rec=json.loads(p.read_text())
  if rec['seed']==301 and (rec['pool']!=0 or rec['dataset']!=0):continue
  src=Path(rec['source']);hp=src/'history.json'
  if not hp.exists():continue
  hist=json.loads(hp.read_text());label=f"tau={rec['tau']}, p{rec['pool']} d{rec['dataset']} s{rec['seed']}"
  axs[0].semilogy([h['iteration'] for h in hist],[h['gradient_relative_to_penalty'] for h in hist],alpha=.5,label=label)
  axs[1].semilogy([h['iteration'] for h in hist],[(max(h.get('icl_prediction_change_RMS',0),h.get('idg_prediction_change_RMS',0),1e-16) if h['iteration'] else np.nan) for h in hist],alpha=.5)
 if (RUN/'pilot_summary.json').exists():
  cc=json.loads((RUN/'pilot_summary.json').read_text())['initialization_comparison']
  for sp in ['icl','idg']:axs[2].semilogy([x['n']/900 for x in cc],[max(x[sp+'_prediction_RMS'],1e-16) for x in cc],'o-',label=sp.upper())
  axs[2].legend(fontsize=7)
 else:axs[2].text(.5,.5,'Initialization pilot in progress',ha='center',transform=axs[2].transAxes,fontsize=8)
 axs[2].set(title='Seed301 vs seed302 prediction RMS',xlabel='tau')
 axs[0].legend(fontsize=5,ncol=2)
 axs[0].axhline(1e-3,color='k',ls=':');axs[1].axhline(1e-5,color='k',ls=':')
 axs[0].set(title='Relative factor gradient',xlabel='solver iteration');axs[1].set(title='Prediction RMS drift',xlabel='solver iteration')
 stamp(fig)
 for ext in ['png','pdf']:fig.savefig(FIG/f'Figure_diagnostics.{ext}',dpi=160)
 plt.close(fig)
 save_json(TAB/'audit.json',dict(complete_pool_rows=len(rows),max_identity_error=max([x['identity_error'] for x in rows],default=0),unbiased='R/(R-1); corrected E0 saved separately',selection_warning='Unfinished/failed jobs are not assumed missing at random. Do not conclude absence of peaks from incomplete coverage.',pool_bootstrap='No CI when B<4; B2 is descriptive only'))
if __name__=='__main__':report()
