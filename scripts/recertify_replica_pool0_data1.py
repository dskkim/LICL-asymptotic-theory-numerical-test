from extend_replica_pool0_certificates import ROOT, Study, read, save_json, np, lock, passes, pool_plot, psutil
from licl.runtime.storage import save_npz
import hashlib
import time

def main():
    st = Study(ROOT, ROOT/'configs/ell9810_kqv_flanks_replica_v1.json')
    key = st.key(900,0,1)
    job = st.run/'theory_full'/key
    with lock(st.run/'pool0_certificate_extension.lock',False):
        if (job/'accepted.json').exists():
            pool_plot(st)
            return
        old = read(job/'result.json')
        z = st.load(st.run/'data'/(key+'.npz'))
        ev = {s:st.load(st.run/'data'/f'eval_pool0_{s}.npz') for s in ('idg','icl')}
        opt,_ = st.setup('theory_full',z)
        oldx = st.load(job/'baseline/latest.npz')['x']
        tag = hashlib.sha256(oldx.tobytes()).hexdigest()[:16]
        candidates = []
        for i in range(2):
            path = job/('extended_certificate_'+tag)/f'perturb{i}/latest.npz'
            cp = st.load(path)
            assert str(cp['config_hash'])==st.hash and str(cp['train_hash'])==old['train_hash']==str(z['hash'])
            candidates.append((float(opt.evaluate(cp['x'])[0]),i,path,cp['x']))
        objective,i,path,x = min(candidates,key=lambda q:q[:2])
        m,base,params = st.metrics('theory_full',opt,x,z,ev)
        assert m['objective']==objective<old['objective'] and m['gradient_relative']<st.c['gradient_relative']
        out = job/'recentered_certificate_v1'
        out.mkdir(exist_ok=False)
        save_npz(out/'latest.npz',x=x,**params,config_hash=st.hash,train_hash=z['hash'])
        save_npz(out/'predictions.npz',**base,train_hash=z['hash'],**{s+'_hash':e['hash'] for s,e in ev.items()})
        save_json(out/'selection.json',dict(source=str(path),objectives=[q[0] for q in candidates],old_objective=old['objective']))
        checks=[]
        used=read(job/'budget.json')['active_seconds_used']
        elapsed=0.
        for j in range(2):
            seed=992201+j
            dx=np.random.default_rng(seed).normal(size=x.shape)
            dx*=1e-3*np.linalg.norm(x)/np.linalg.norm(dx)
            start=time.monotonic()
            _,m2,p2,_=st.fit('theory_full',z,ev,x+dx,out/f'perturb{j}',min(600,st.c['recovery_cap_seconds']-used))
            sec=time.monotonic()-start
            used+=sec;elapsed+=sec
            result=dict(seed=seed,gradient_relative=m2['gradient_relative'],objective_relative_difference=abs(m2['objective']-objective)/objective,**{s+'_RMS':float(np.sqrt(np.mean((p2[s]-base[s])**2))) for s in ev},seconds=sec)
            checks.append(result)
            save_json(out/'checks.json',checks)
            save_json(job/'budget.json',dict(active_seconds_used=used,updated=time.time()))
            print(result,flush=True)
        passed=all(passes(st.c,v) for v in checks)
        result=dict(**st.meta(900,0,1,z,ev),**m,checks=checks,certified=passed,strict_pass=passed and all(max(v['icl_RMS'],v['idg_RMS'])<st.c['strict_RMS'] for v in checks),source=str(out),predictions=str(out/'predictions.npz'),job_wall_seconds=elapsed,selected_checkpoint=str(path))
        save_json(out/'result.json',result)
        if passed:
            save_json(job/'accepted.json',result)
            pool_plot(st)
        print('certified',passed,flush=True)

if __name__=='__main__':
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    main()
