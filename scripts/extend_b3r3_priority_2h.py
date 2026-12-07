"""Continue the eight remaining active affine realizations after the two v3 jobs."""
from extend_twohour_dynamics_v3 import ROOT, Study, lock, record, plot, save_json
from pathlib import Path
import json, os, time, shutil, traceback
import psutil

def read(p):
    return json.loads(p.read_text())

def main():
    psutil.Process().cpu_affinity([4,5])
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    st=Study(ROOT,ROOT/'configs/ell9810_b4r4.json')
    out=st.run/'b3r3_priority_2h_v1'
    prior=st.run/'twohour_dynamics_v3'
    model=st.run/'affine_full'
    keys=[(b,r,st.key(990,b,r)) for b in range(4) for r in range(4)]
    with lock(out/'queue.lock',False):
        manifest=out/'manifest.json'
        if not manifest.exists():
            covered={row['job'] for row in read(prior/'manifest.json')['jobs']}
            jobs=[]
            for b,r,k in keys:
                if b != 1 or r not in (0,3) or (model/k/'accepted.json').exists():continue
                used=read(model/k/'budget.json')['active_seconds_used']
                jobs.append(dict(job=k,pool=b,dataset=r,prior_used=used,cap=used+7200))
            save_json(manifest,dict(jobs=jobs,target='three pools with three certified datasets',extra_seconds_each=7200))
        jobs=read(manifest)['jobs']
        while read(prior/'status.json')['state']!='complete':
            state=read(prior/'status.json')['state']
            if state in ('failed','paused'):raise RuntimeError('Preceding queue '+state)
            save_json(out/'status.json',dict(state='waiting_previous',pending=len(jobs),pid=os.getpid(),updated=time.time()))
            time.sleep(20)
        with lock(model/'worker.lock',True):
            for _,_,k in keys:
                src=Path(read(model/k/('accepted.json' if (model/k/'accepted.json').exists() else 'result.json'))['predictions'])
                for folder in ('ensemble_start','ensemble_current'):
                    dest=out/folder/(k+'.npz');dest.parent.mkdir(exist_ok=True)
                    if not dest.exists():shutil.copy2(src,dest)
            while True:
                counts=[sum((model/k/'accepted.json').exists() for pool,_,k in keys if pool==b) for b in range(4)]
                pending=[j for j in jobs if not (out/(j['job']+'_done.json')).exists()]
                if not pending or sum(c>=3 for c in counts)>=3:break
                def priority(j):
                    count=counts[j['pool']]
                    grad=read(model/j['job']/'result.json')['gradient_relative']
                    return (count>=3,-count,grad,j['pool'],j['dataset'])
                j=min(pending,key=priority);k=j['job'];jd=model/k
                st.c=dict(st.c,recovery_cap_seconds=j['cap'])
                hp=out/(k+'_windows.json');rows=read(hp) if hp.exists() else [record(st,out,k,time.time(),0)]
                while not (jd/'accepted.json').exists():
                    used=read(jd/'budget.json')['active_seconds_used']
                    left=j['cap']-used
                    if left<=5:break
                    if (st.run/'PAUSE_REQUESTED').exists() or (out/'PAUSE_REQUESTED').exists():raise RuntimeError('Pause requested')
                    if time.time()+5>=read(st.run/'pilot_gate.json')['main_deadline']:raise RuntimeError('Study deadline')
                    save_json(out/'status.json',dict(state='running',job=k,pool_counts=counts,prior_used=used,pid=os.getpid(),updated=time.time()))
                    start=time.time();st.job('affine_full',990,j['pool'],j['dataset'],min(1200,left))
                    shutil.copy2(jd/'baseline/predictions.npz',out/'ensemble_current'/(k+'.npz'))
                    used=read(jd/'budget.json')['active_seconds_used']
                    rows.append(record(st,out,k,start,used-j['prior_used']));save_json(hp,rows)
                save_json(out/(k+'_done.json'),dict(job=k,certified=(jd/'accepted.json').exists(),final=rows[-1]))
            save_json(out/'status.json',dict(state='complete',pool_counts=counts,updated=time.time()))
if __name__=='__main__':
    try:main()
    except Exception:
        save_json(ROOT/'runs/ell9810_b4r4_v1/b3r3_priority_2h_v1/failure.json',dict(traceback=traceback.format_exc()))
        raise
