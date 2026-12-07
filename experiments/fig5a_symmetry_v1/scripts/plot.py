"""Report only saved models. No training, tuning, or curve digitization."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(ROOT/'experiments/full_linear_fig5a/scripts'))
from diagnose_reduced import H,load,writecsv
from model import decomposition
from licl.analysis.theory.asymptotic import theory
OUT=ROOT/'results/tables/fig5a_symmetry_v1';FIG=ROOT/'results/figures/fig5a_symmetry_v1'

def asymptotic(t):
 # Exact kappa->infinity, lambda->0 limit of Lu Eq.15 / official ridgeless_icl.
 gamma=1.01;floor=.01+gamma/(1+gamma)
 return floor/(1-t)+(1-t)/(1+gamma) if t<1 else floor*t/(t-1)

def savefig(f,name):
 for ext in ['png','pdf']:f.savefig(FIG/(name+'.'+ext),dpi=170)
 plt.close(f)

def main():
 for p in [OUT,FIG]:p.mkdir(parents=True,exist_ok=True)
 ar=[]
 for p in RUN.glob('A_d*/metrics.json'):ar.extend(json.loads(p.read_text()))
 assert ar;writecsv(OUT/'A_models.csv',ar)
 # Independent finite-kappa limit agrees; no hand-estimated Fig5 values.
 sys.path.insert(0,str(ROOT/'experiments/full_linear_fig5a/vendor'));from theory_common import ridgeless_icl
 for t in [.2,.7,.9,1.1,1.3,2.,5.]:np.testing.assert_allclose(asymptotic(t),ridgeless_icl(1.,1e8,t,.01),rtol=1e-6)
 xs=np.r_[np.linspace(.2,.99,300),np.linspace(1.01,5,400)];writecsv(OUT/'A_theory.csv',[dict(tau=float(t),icl_mse=asymptotic(t),kappa='infinity',lambda_theory=0.,alpha=1.,noise_variance=.01) for t in xs])
 f,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained');agg=[]
 for ax in axs:
  for xx in [xs[xs<1],xs[xs>1]]:ax.plot(xx,[asymptotic(t) for t in xx],'k-',lw=1,label='Reduced ridgeless asymptotic' if xx[0]<1 else None)
  ax.axvline(1,color='gray',ls=':');ax.set(xlabel=r'$\tau=n/d^2$',ylabel='Total ICL test MSE');ax.grid(alpha=.2)
 for d,col in [(40,'tab:orange'),(80,'tab:green')]:
  for mode,ax in [('matched',axs[0]),('last',axs[1])]:
   target=64000 if mode=='matched' else 128000
   rr=[r for r in ar if r['d']==d and r['step']==target];tt=sorted(set(r['tau'] for r in rr));mm=[];ss=[]
   for t in tt:
    vals=[r['icl_mse'] for r in rr if r['tau']==t];mm.append(np.mean(vals));ss.append(np.std(vals,ddof=1) if len(vals)>1 else 0.);agg.append(dict(mode=mode,d=d,tau=t,step=target,R=len(vals),icl_mse=float(mm[-1]),between_dataset_SD=float(ss[-1])))
   ax.errorbar(tt,mm,yerr=ss,fmt='o-',color=col,label=f'd={d}, {target//1000}k; R='+str(len(rr)//max(1,len(tt))))
 partial=[r for r in ar if r['d']==80 and r['step'] not in [32000,64000,128000,256000]]
 if partial:
  r=partial[-1];axs[1].plot(r['tau'],r['icl_mse'],'o',mfc='none',mec='tab:green',label=f'd80 partial {r["step"]//1000}k (unmatched)')
 for ax in axs:ax.set_xlim(.6,1.4);ax.set_ylim(0,max(12,max(r['icl_mse'] for r in ar)*1.2));ax.legend(fontsize=8)
 axs[0].set_title('Matched 64k budget (not a convergence claim)');axs[1].set_title('128k completed points only; bars = run SD')
 savefig(f,'Figure_A');writecsv(OUT/'A_summary.csv',agg)
 # The original paper spans tau up to5; zoom is explicit and no digitization is used.
 f,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
 for d,col in [(40,'tab:orange'),(80,'tab:green')]:
  for t in [.7,1.,1.3]:
   rr=sorted([r for r in ar if r['d']==d and r['tau']==t and r['rep']==0],key=lambda r:r['step']);lab=f'd{d}, tau{t}'
   axs[0].loglog([r['step'] for r in rr],[r['train_mse'] for r in rr],'o-',label=lab)
   axs[1].semilogx([r['step'] for r in rr],[r['icl_mse'] for r in rr],'o-',label=lab)
   pp=[r for r in rr if r['prediction_rms_change'] is not None];axs[2].loglog([r['step'] for r in pp],[r['prediction_rms_change'] for r in pp],'o-',label=lab)
 for ax,title in zip(axs,['Training MSE','Total ICL test MSE','ICL prediction RMS change']):ax.set(xlabel='Gradient updates',ylabel=title);ax.grid(alpha=.2);ax.legend(fontsize=7)
 axs[2].set_title('Since preceding saved checkpoint',fontsize=10)
 savefig(f,'Figure_C')
 continued_count=len(list(RUN.glob('B_n*/continued.json')))
 assert continued_count in [0,24], 'Do not mix partially continued ensembles'
 br=[json.loads(p.read_text()) for p in RUN.glob('B_n*/result.json')]
 if br:writecsv(OUT/'B_models.csv',br)
 if len(br)!=24:save_json(OUT/'completion.json',dict(A_models=len(set((r['d'],r['n'],r['rep']) for r in ar)),B_models=len(br),B_figure='not generated: incomplete ensemble'));return
 base=ROOT/'runs/full_linear_fig5a_main_v1';l2=ROOT/'runs/full_linear_weak_l2_1e6_v1';ridge=ROOT/'runs/full_linear_reduced_diagnostic';pr=[];maxres=0.
 for n in [450,630,900]:
  for b in range(2):
   for sp in ['icl','idg']:
    z=load(base/f'eval_pool{b}_{sp}.npz');y=z['y'];eh=str(z['hash'])
    for method in ['unconstrained_AdamW','unconstrained_factorL2','constrained_RLA','reduced_ridge']:
     ff=[];tr=[];dist=[]
     for r in range(4):
      name=f'n{n}_pool{b}_data{r}';dh=str(load(base/name/'data.npz')['hash'])
      if method=='constrained_RLA':
       p=load(RUN/('B_'+name)/'result.npz');assert str(p[sp+'_hash'])==eh and str(p['train_hash'])==dh;tr.append(next(x['train_mse'] for x in br if x['n']==n and x['pool']==b and x['dataset']==r))
      elif method=='reduced_ridge':p=load(ridge/(name+'.npz'));assert str(p['train_hash'])==dh;tr.append(float(p['train_mse']))
      else:
       root=base if method=='unconstrained_AdamW' else l2;p=load(root/name/'pred_1100000.npz');assert str(p[sp+'_hash'])==eh and str(p['train_hash'])==dh;tr.append(float(p['train_mse']))
      ff.append(p[sp]);ref=load(ridge/(name+'.npz'))[sp];dist.append(float(np.mean((p[sp]-ref)**2)))
     dec=decomposition(ff,y);maxres=max(maxres,abs(dec['EQ']-dec['E0']-dec['E1']));pr.append(dict(method=method,n=n,tau=n/900,pool=b,split=sp,train_mse=float(np.mean(tr)),prediction_RMS_to_ridge=float(np.sqrt(np.mean(dist))),**dec))
 writecsv(OUT/'B_per_pool.csv',pr)
 summary=[]
 for method in sorted(set(r['method'] for r in pr)):
  for sp in ['icl','idg']:
   for n in [450,630,900]:
    rows=[r for r in pr if r['method']==method and r['split']==sp and r['n']==n];summary.append(dict(method=method,n=n,tau=n/900,split=sp,**{k:float(np.mean([r[k] for r in rows])) for k in ['train_mse','EQ','E0','E1','E1_unbiased','E0_corrected','prediction_RMS_to_ridge']}))
 writecsv(OUT/'B_summary.csv',summary)
 writecsv(OUT/'B_theory.csv',[dict(tau=float(t),**theory(float(t),3e-5,gamma=.01,kappa=.5,sigma=.3)) for t in np.linspace(.35,1.1,300)])
 for sp,name in [('idg','Figure_B'),('icl','Figure_B_ICL')]:
  f,ax=plt.subplots(figsize=(8,5),layout='constrained');tt=np.linspace(.35,1.1,300);key=sp+'_E1';ax.plot(tt,[theory(float(t),3e-5,gamma=.01,kappa=.5,sigma=.3)[key] for t in tt],'k-',lw=1,label='Asymptotic reduced linear attention, lambda=3e-5')
  for method in sorted(set(r['method'] for r in pr)):
   rr=[r for r in summary if r['method']==method and r['split']==sp];labels={'constrained_RLA':'Constrained KQV: reduced linear attention 3e-5 (bounded fit)','reduced_ridge':'Direct reduced linear attention 3e-5','unconstrained_AdamW':'Full KQV: AdamW decay1e-4, 1.1M','unconstrained_factorL2':'Full KQV: factor L2=1e-6, 1.1M'};line=ax.plot([r['tau'] for r in rr],[r['E1_unbiased'] for r in rr],'o-',label=labels[method])[0]
   for b in range(2):
    pp=[r for r in pr if r['method']==method and r['split']==sp and r['pool']==b];ax.plot([r['tau'] for r in pp],[r['E1_unbiased'] for r in pp],':',alpha=.35,color=line.get_color())
  ax.axvline(.5,color='gray',ls=':');ax.axvline(1,color='gray',ls=':');ax.set(xlabel=r'$\tau$',ylabel=f'{sp.upper()} fluctuation E1 (R/(R-1) corrected)',title='B=2 pools, R=4 datasets; thin dotted = individual pools');ax.grid(alpha=.2);ax.legend(fontsize=8);savefig(f,name)
 bh=[]
 for p in RUN.glob('B_n*/history.json'):bh.extend(json.loads(p.read_text()))
 if bh:
  writecsv(OUT/'B_history.csv',bh);f,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
  for n in [450,630,900]:
   rr=[r for r in bh if r['n']==n and r['pool']==0 and r['dataset']==0]
   axs[0].semilogy([r['iteration'] for r in rr],[r['objective_gap'] for r in rr],label=f'tau={n/900}')
   axs[1].semilogy([r['iteration'] for r in rr],[r['idg_prediction_rms_change'] for r in rr],label=f'tau={n/900}')
  for ax,ylabel in zip(axs,['Objective gap to exact ridge','IDG prediction RMS change /100 iterations']):ax.set(xlabel='L-BFGS iterations (not Adam updates)',ylabel=ylabel);ax.legend();ax.grid(alpha=.2)
  savefig(f,'Figure_C_B')
 save_json(OUT/'completion.json',dict(A_models=len(set((r['d'],r['n'],r['rep']) for r in ar)),B_models=len(br),EQ_E0_E1_max_residual=maxres,theory_infinite_kappa_check='official finite kappa1e8 limit agrees rtol1e-6',note='Three tau points cannot establish two local maxima. B changes constraints, optimizer and objective together.'))
if __name__=='__main__':main()