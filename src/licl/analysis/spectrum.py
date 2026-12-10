"""Draw the empirical ridgeless Gauss–Newton spectra from archived SVD values."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from licl.model.affine import pred
from licl.model.reduced_linear_attention import features_from_gram

def prediction_jacobian(m,cp,G,q,config):
    if m=="ridge":return features_from_gram(dict(G=G,q=q),30,config["ell"])
    if m=="affine":return pred(cp["full_parameters"],G,q,True,config["affine_scale"])[1]
    g=G[:,:31,:31];q=q[:,:31];Q,K,v=cp["Q"],cp["K"],cp["V"][-1]
    l=q@Q;right=g@v;n=len(q)
    return config["bias_free_scale"]*np.column_stack(((q[:,:,None]*(right@K)[:,None,:]).reshape(n,-1),(right[:,:,None]*l[:,None,:]).reshape(n,-1),np.einsum("nij,nj->ni",g,l@K.T)))

def positive_spectrum(jacobian):
    """Positive eigenvalues of 2 J.T J / n, from the unregularized Jacobian."""
    from scipy.linalg import svdvals
    s=svdvals(jacobian)
    threshold=np.finfo(float).eps*max(jacobian.shape)*s[0]
    return 2*s[s>threshold]**2 / len(jacobian)

def main():
    root=Path(__file__).resolve().parents[3]
    out=root/"results/figures"
    with (root/"data/gauss_newton_rank_audit.csv").open() as f:
        entries=list(csv.DictReader(f))
    with np.load(root/"data/gn_positive.npz") as archive:
        values={key:archive[key] for key in archive.files}
    styles = {'ridge':('Reduced linear attention',930,'#107650'),
              'qfirst':('Bias-free full KQV',960,'#8446a2'),
              'affine':('Affine full KQV',1022,'#176ab0')}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'stix'})
    fig,axes=plt.subplots(2,3,figsize=(12.2,6.5),sharex='col',sharey='row',gridspec_kw={'height_ratios':[3.2,1.15]})
    fig.subplots_adjust(wspace=.14,hspace=.12,top=.85,bottom=.16)
    fig.suptitle('Gauss-Newton Hessian spectrum',fontsize=16,y=.986)
    fig.text(.5,.92,r'Training parameters  •  $2J^\mathsf{T}J/n$  •  $\kappa=0.5$, $\ell=9810$',ha='center')
    rng=np.random.default_rng(721)
    for col,(model,(label,independent,color)) in enumerate(styles.items()):
        upper,lower=axes[:,col]
        by_tau={}
        for entry in entries:
            if entry['model']!=label: continue
            n,b,r=map(int,(entry['n'],entry['pool'],entry['dataset']))
            tau=n/900
            P=int(entry["training_parameters"])
            ev=values[f"{model}_{n}_{b}_{r}"]
            rank=len(ev)
            assert rank==int(entry["rank"])
            upper.scatter(tau+rng.uniform(-.007,.007,rank),ev,s=.7,color=color,alpha=.28,linewidths=0,rasterized=True)
            frac=(P-rank)/P
            by_tau.setdefault(tau,[]).append(frac)
        t=sorted(by_tau); lower.plot(t,[np.mean(by_tau[x]) for x in t],color=color,marker='o',ms=3.5)
        if model!='ridge':
            lower.axhline((P-independent)/P,ls='--',color='.4',lw=.9,zorder=0)
        upper.set_title(label,fontsize=12); upper.set_yscale('log')
        lower.set_ylim(-.04,1);lower.set_xlabel(r'Sample complexity  $\tau=n/d^2$')
        for axis in (upper,lower):
            axis.grid(axis='y',color='#d9dde1',lw=.55);axis.set_axisbelow(True)
            for x in (.5,1.):axis.axvline(x,color='.5',ls=':',lw=.9,zorder=0)
            axis.set_xlim(.26,1.44)
        lower.set_xticks([.3,.5,.7,.9,1.,1.1,1.3])
    axes[0,0].set_ylabel('Positive eigenvalues');axes[1,0].set_ylabel('Zero-eigenvalue fraction')
    fig.text(.5,.029,r'Dotted: $\tau=\kappa,1$.   Horizontal dashed: predicted residual fraction.   One dataset per pool; 3 pools for new affine points, 4 otherwise.',ha='center',fontsize=9)
    for ext in ('png','pdf'):
        fig.savefig(out/f'gauss_newton_hessian_spectrum.{ext}',dpi=260,bbox_inches='tight')

if __name__=="__main__":main()
