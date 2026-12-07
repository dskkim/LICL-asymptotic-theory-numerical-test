"""Matched Adam continuation from the immutable November 27 checkpoint."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import sys,time,json,hashlib
import psutil
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from licl.model.affine import pred
from licl.training.study import Study
from licl.runtime.storage import save_json,save_npz
from licl.runtime.locking import lock

def main():
    proc=psutil.Process()
    proc.cpu_affinity([2,3])
    proc.nice(psutil.IDLE_PRIORITY_CLASS)
    st=Study(root,root/'configs/ell9810_b4r4.json')
    out=st.run/'adam_matched_2h_v1'
    prior=st.run/'twohour_dynamics_v2'
    job='n990_pool1_data0'
    ref=st.run/'adam_comparison_v1'
    meta=json.loads((ref/'manifest.json').read_text())
    cp=ref/'source.npz'
    assert hashlib.sha256(cp.read_bytes()).hexdigest()==meta['sha256']
    v0=st.load(cp)['full_parameters']
    z=st.load(st.run/'data'/f'{job}.npz')
    assert str(z['hash'])==meta['train_hash']
    ev={s:st.load(st.run/'data'/f'eval_pool1_{s}.npz') for s in ('idg','icl')}
    assert all(str(e['hash'])==meta['eval_hashes'][s] for s,e in ev.items())
    G=z['G'].astype(float); q=z['q'].astype(float); y=z['y']; scale=st.c['affine_scale']; lam=st.c['lambda_nn']
    def fg(v):
        p,J=pred(v,G,q,True,scale)
        r=p-y
        mse=float(np.mean(r*r))
        return mse+lam/2*(v@v),2*(r@J)/len(y)+lam*v,mse
    def predictions(v):
        return {s:pred(v,e['G'].astype(float),e['q'].astype(float),scale=scale) for s,e in ev.items()}
    def ratio(v,g):
        return float(np.linalg.norm(g)/(lam*np.linalg.norm(v))/st.c['gradient_relative'])
    base=predictions(v0)
    old=json.loads((prior/f'{job}_windows.json').read_text())
    rates=[1e-5,1e-6,1e-7,1e-8]
    with lock(out/'run.lock',False):
        if (out/'complete.json').exists():return
        save_json(out/'design.json',dict(source=meta,rates=rates,pilot_seconds=120,selection='minimum endpoint full training objective',main_seconds=7200,window_seconds=1200))
        for arm in ['pilot_'+str(r) for r in rates]+['main']:
            path=out/arm;path.mkdir(exist_ok=True)
            if (path/'end.json').exists():continue
            if arm=='main':
                scores={r:json.loads((out/('pilot_'+str(r))/'end.json').read_text())['objective'] for r in rates}
                lr=min(scores,key=scores.get)
                save_json(out/'selection.json',dict(lr=lr,scores=scores))
            else:lr=float(arm[6:])
            target=7200 if arm=='main' else 120
            v=v0.copy();m=np.zeros_like(v);s2=m.copy();step=0;elapsed=0.;samples=[];idx=0
            state=path/'resume.npz'
            if state.exists():
                a=st.load(state);v,m,s2=a['v'],a['m'],a['s2'];step=int(a['step']);elapsed=float(a['elapsed']);idx=int(a['idx']);samples=list(a['samples'])
            prev=st.load(path/f'pred_{idx}.npz') if idx else base
            start=time.monotonic();lastsave=elapsed
            save_json(out/'status.json',dict(arm=arm,lr=lr,pid=os.getpid(),elapsed=elapsed))
            while True:
                f,g,mse=fg(v);t=elapsed+time.monotonic()-start
                if arm=='main' and (not samples or t>=samples[-1][0]+20):samples.append([t,ratio(v,g)])
                if arm=='main' and idx<6 and t>=(idx+1)*1200:
                    idx+=1;pp=predictions(v);record=old[idx];oldp=st.load(prior/'windows'/job/f'{idx:02d}'/'predictions.npz')
                    oldprev=st.load(prior/'windows'/job/f'{idx-1:02d}'/'predictions.npz') if idx>1 else base
                    row=dict(seconds=t,lr=lr,objective=f,mse=mse,gradient_ratio=ratio(v,g),median=float(np.median(np.array(samples)[:,1])),q90=float(np.quantile(np.array(samples)[:,1],.9)),existing={k:record[k] for k in ('objective','train_mse','gradient_ratio','window_gradient_median','window_gradient_q90')})
                    for split in pp:
                        def rms(a,b):return float(np.sqrt(np.mean((a-b)**2)))
                        row[split]=dict(adam_window=rms(pp[split],prev[split]),existing_window=rms(oldp[split],oldprev[split]),adam_from_start=rms(pp[split],base[split]),existing_from_start=rms(oldp[split],base[split]))
                    save_npz(path/f'pred_{idx}.npz',**pp);save_json(path/f'comparison_{idx}.json',row);prev=pp;samples=[];lastsave=-100
                if t-lastsave>=60 or t>=target:
                    save_npz(state,v=v,m=m,s2=s2,step=step,elapsed=t,idx=idx,samples=np.array(samples))
                    save_json(out/'status.json',dict(arm=arm,lr=lr,pid=os.getpid(),seconds=t,step=step,objective=f,gradient_ratio=ratio(v,g),windows=idx))
                    lastsave=t
                if t>=target:
                    save_json(path/'end.json',dict(seconds=t,step=step,objective=f,mse=mse,gradient_ratio=ratio(v,g)));break
                step+=1;m=.9*m+.1*g;s2=.999*s2+.001*g*g
                v-=lr*(m/(1-.9**step))/(np.sqrt(s2/(1-.999**step))+1e-8)
        end=json.loads((out/'main/end.json').read_text());checks=[]
        if end['gradient_ratio']<1:
            opt,_=st.setup('affine_full',z);v=st.load(out/'main/resume.npz')['v'];x=v[opt.free];pp=predictions(v)
            for j in range(2):
                dx=np.random.default_rng(991201+j).normal(size=len(x));dx*=1e-3*np.linalg.norm(x)/np.linalg.norm(dx)
                _,cr,pc,_=st.fit('affine_full',z,ev,x+dx,out/f'certificate_{j}',st.c['certificate_seconds'])
                checks.append(dict(gradient=cr['gradient_relative'],objective_rel=abs(cr['objective']-end['objective'])/end['objective'],rms=max(float(np.sqrt(np.mean((pc[k]-pp[k])**2))) for k in pp)))
        passed=len(checks)==2 and all(c['gradient']<1e-3 and c['objective_rel']<1e-7 and c['rms']<1e-3 for c in checks)
        save_json(out/'complete.json',dict(certified=passed,checks=checks,**end))
if __name__=='__main__':main()
