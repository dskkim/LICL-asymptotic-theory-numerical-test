"""Extend only failed perturbation certificates for the two held pool-0 models."""
from replicate_interpolation import ROOT, Study, read, save_json, np, lock, decomposition
import hashlib
import shutil
import time
import psutil

def passes(c, m):
    return (m['gradient_relative'] < c['gradient_relative'] and
            m['objective_relative_difference'] < c['objective_relative'] and
            max(m['idg_RMS'],m['icl_RMS']) < c['prediction_RMS'])

def extend(st,r):
    key=st.key(900,0,r);job=st.run/'theory_full'/key
    if (job/'accepted.json').exists():return
    original=read(job/'result.json'); c=st.c
    z=st.load(st.run/'data'/(key+'.npz'))
    ev={s:st.load(st.run/'data'/f'eval_pool0_{s}.npz') for s in ('icl','idg')}
    cp=st.load(job/'baseline/latest.npz')
    assert str(cp['train_hash'])==str(z['hash'])==original['train_hash'] and str(cp['config_hash'])==st.hash
    opt,_=st.setup('theory_full',z)
    m,base,_=st.metrics('theory_full',opt,cp['x'],z,ev)
    np.testing.assert_allclose(m['objective'],original['objective'],rtol=1e-12,atol=0)
    assert m['gradient_relative']<c['gradient_relative']
    stored=st.load(original['predictions'])
    for sp,e in ev.items():
        assert str(e['hash'])==original['eval_hashes'][sp]==str(stored[sp+'_hash'])
        np.testing.assert_allclose(base[sp],stored[sp],atol=1e-10,rtol=1e-10)
    tag=hashlib.sha256(cp['x'].tobytes()).hexdigest()[:16]
    src=job/('certificate_'+tag);out=job/('extended_certificate_'+tag);out.mkdir(exist_ok=True)
    budget=read(job/'budget.json')['active_seconds_used']
    checks=[]
    for j,old in enumerate(original['checks']):
        if passes(c,old):
            checks.append(old);continue
        folder=out/f'perturb{j}';folder.mkdir(exist_ok=True)
        if not (folder/'latest.npz').exists():shutil.copy2(src/f'perturb{j}/latest.npz',folder/'latest.npz')
        pert=st.load(folder/'latest.npz')
        assert str(pert['config_hash'])==st.hash and str(pert['train_hash'])==original['train_hash']
        start=time.monotonic()
        _,metric,pred,_=st.fit('theory_full',z,ev,pert['x'],folder,min(600,c['recovery_cap_seconds']-budget))
        sec=time.monotonic()-start;budget+=sec
        checks.append(dict(gradient_relative=metric['gradient_relative'],objective_relative_difference=abs(metric['objective']-m['objective'])/m['objective'],**{sp+'_RMS':float(np.sqrt(np.mean((pred[sp]-base[sp])**2))) for sp in ev},seconds=old['seconds']+sec,extra_seconds=sec))
        save_json(job/'budget.json',dict(active_seconds_used=budget,updated=time.time()))
    assert len(checks)==2
    passed=all(passes(c,x) for x in checks)
    result=dict(original,checks=checks,certified=passed,strict_pass=passed and all(max(x['idg_RMS'],x['icl_RMS'])<c['strict_RMS'] for x in checks),certificate_extension=str(out))
    save_json(out/'result.json',result)
    if passed:save_json(job/'accepted.json',result)
    print(key,passed,[(v['gradient_relative'],v.get('extra_seconds',0)) for v in checks],flush=True)

def pool_plot(st):
    from matplotlib import use
    use('Agg')
    import matplotlib.pyplot as plt
    yy=[];parent=ROOT/'runs'/st.c['parent_run']
    for n,folder in ((900,st.run),(945,parent),(990,st.run)):
        ev=st.load(folder/'data/eval_pool0_idg.npz')
        if yy:assert eh==str(ev['hash'])
        eh=str(ev['hash']);pred=[]
        for r in range(6):
            file=folder/'theory_full'/st.key(n,0,r)/'accepted.json'
            if not file.exists():return
            a=read(file);p=st.load(a['predictions'])
            assert a['certified'] and a['eval_hashes']['idg']==str(p['idg_hash'])==eh and a['train_hash']==str(p['train_hash'])
            pred.append(p['idg'])
        yy.append(decomposition(pred,ev['y'])['E1_unbiased'])
    delta=[yy[0]-yy[1],yy[2]-yy[1]]
    save_json(st.run/'pool0_valley.json',dict(pool=0,R=6,tau=[1,1.05,1.1],E1=yy,differences=delta))
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained');t=[1,1.05,1.1]
    ax.plot(t,yy,'o-',color='#24689a');ax.margins(x=.13,y=.28)
    for x,y in zip(t,yy):ax.annotate(f'{y:.3f}',(x,y),xytext=(0,9),textcoords='offset points',ha='center')
    ax.set(xticks=t,xlabel='Sample complexity (tau)',ylabel='IDG E1 (R corrected)',title='Independent theory-full KQV: pool 0, six datasets')
    ax.grid(axis='y',alpha=.25)
    dest=ROOT/'results/figures'/st.c['run_id'];dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/'pool0_valley.png',dpi=180);plt.close(fig)
    print(yy,delta,flush=True)

if __name__=='__main__':
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    st=Study(ROOT,ROOT/'configs/ell9810_kqv_flanks_replica_v1.json')
    with lock(st.run/'pool0_certificate_extension.lock',False):
        for r in (1,2):extend(st,r)
        pool_plot(st)
