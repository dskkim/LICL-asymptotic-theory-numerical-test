"""Train the two flanks and compare all three independently replicated tau points."""
from replicate_interpolation import ROOT, Study, decomposition, lock, np, read, save_json
from licl.analysis.evaluation.ensemble import pool_bootstrap
import shutil
import time
import traceback

def report(st,parent):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tau=np.array([1.,1.05,1.1])
    values=[]
    ids=[]
    for b in range(6):
        row=[]
        for n,folder in [(900,st.run),(945,parent),(990,st.run)]:
            jobs=[folder/'theory_full'/st.key(n,b,r)/'accepted.json' for r in range(6)]
            if not all(f.exists() for f in jobs):
                break
            ev=st.load(folder/'data'/f'eval_pool{b}_idg.npz')
            if row:
                assert eval_hash==str(ev['hash'])
            eval_hash=str(ev['hash'])
            predictions=[]
            for r,file in enumerate(jobs):
                result=read(file)
                assert result['certified'] and (result['n'],result['pool'],result['dataset'])==(n,b,r)
                p=st.load(result['predictions'])
                assert str(p['idg_hash'])==result['eval_hashes']['idg']==eval_hash
                assert str(p['train_hash'])==result['train_hash']
                predictions.append(p['idg'])
            row.append(decomposition(predictions,ev['y'])['E1_unbiased'])
        if len(row)==3:
            ids.append(b);values.append(row)
    if not values:return 0
    y=np.asarray(values)
    d=y[:,[0,2]]-y[:,[1]]
    final=len(ids)==6
    contrasts=d.mean(axis=0)
    intervals=np.array([pool_bootstrap(v) for v in d.T]) if final else None
    label='final' if final else 'interim'
    info=dict(pool_ids=ids,R=6,tau=tau.tolist(),E1=y.tolist(),mean=y.mean(0).tolist(),differences=d.tolist(),mean_differences=contrasts.tolist(),positive_counts=(d>0).sum(0).tolist(),both_positive_count=int(np.all(d>0,axis=1).sum()),paired_CI95=intervals.tolist() if final else None,valley_supported=bool(np.all(intervals[:,0]>0)) if final else None)
    save_json(st.run/(label+'_comparison.json'),info)
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for i,v in zip(ids,y):a.plot(tau,v,'o-',lw=1,alpha=.45)
    a.plot(tau,y.mean(0),'ko-',label='Pool mean',lw=2)
    a.set(xlabel='Sample complexity (tau)',ylabel='IDG E1 (R corrected)',xticks=tau,title=f'Independent theory-full KQV: {len(ids)}/6 pools')
    a.legend()
    for i,v in zip(ids,d):b.scatter(np.array([0,1])+(i-2.5)*.035,v,s=24)
    b.axhline(0,ls=':',c='.5')
    if final:b.errorbar([0,1],contrasts,yerr=np.vstack([contrasts-intervals[:,0],intervals[:,1]-contrasts]),fmt='kD',capsize=5,label='Mean and paired 95% bootstrap CI');b.legend(fontsize=8)
    b.set(xticks=[0,1],xticklabels=['1.00 minus 1.05','1.10 minus 1.05'],ylabel='Within-pool difference in IDG E1',title='Positive on both sides indicates a valley',xlim=(-.3,1.3))
    folder=ROOT/'results/figures'/st.c['run_id'];folder.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']:fig.savefig(folder/(label+'.'+ext),dpi=160)
    plt.close(fig)
    return len(ids)

def main(st):
    parent=ROOT/'runs'/st.c['parent_run']
    original=read(parent/'config.json')
    for k in original.keys()-{'ns','run_id','parent_run','reuse'}:assert st.c[k]==original[k],k
    with lock(st.run/'worker.lock',False):
        for b in range(6):
            for split in ['idg','icl']:
                src=parent/'data'/f'eval_pool{b}_{split}.npz';dst=st.run/'data'/src.name
                if src.exists() and not dst.exists():
                    dst.parent.mkdir(exist_ok=True);shutil.copyfile(src,dst)
            for r in range(6):
                for n in st.c['ns']:
                    key=st.key(n,b,r);job=st.run/'theory_full'/key
                    if (job/'accepted.json').exists():continue
                    prior=read(job/'budget.json')['active_seconds_used'] if (job/'budget.json').exists() else 0
                    for seconds in [st.c['first_pass_seconds'],st.c['recovery_cap_seconds']]:
                        left=st.c['recovery_cap_seconds']-prior
                        if left<1:break
                        st.write_status('running',job=key)
                        st.job('theory_full',n,b,r,min(left,seconds))
                        if (job/'accepted.json').exists():break
                        prior=read(job/'budget.json')['active_seconds_used']
            report(st,parent)
        while report(st,parent)<6:
            if len(list((st.run/'theory_full').glob('*/accepted.json')))<72 or read(parent/'status.json')['state'] in ('needs_diagnosis','failed','complete'):
                if report(st,parent)==6:break
                st.write_status('needs_diagnosis');return
            st.write_status('waiting_for_tau105');time.sleep(30)
        st.write_status('complete')

if __name__=='__main__':
    st=Study(ROOT,ROOT/'configs/ell9810_kqv_flanks_replica_v1.json')
    try:main(st)
    except Exception:
        save_json(st.run/'failure.json',dict(traceback=traceback.format_exc()));raise
