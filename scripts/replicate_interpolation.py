"""Audit the original n945 certificates, expand the paired ridge cohort, or replicate KQV."""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable]='1'
from pathlib import Path
import json, sys, time, csv, shutil
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from licl.training.study import Study
from licl.runtime.storage import save_json,fingerprint
from licl.runtime.locking import lock
from licl.analysis.evaluation.ensemble import decomposition,pool_bootstrap
from licl.model.bias_free import full_grad

def read(p):return json.loads(p.read_text())
runs=ROOT/'runs'
original=runs/'ell9810_interpolation_dense_b6r6_v1'
peak=runs/'ell9810_peak_b6r6_v1'
def study(label):
    return Study(ROOT,ROOT/'configs'/('ell9810_'+label+'_v1.json'))
def audit():
    st=study('kqv_tau105_replica')
    c=read(original/'config.json'); stats=[]; pools=[]; hashes=set()
    for b in range(6):
        ev={}
        for sp in ('icl','idg'):
            e=st.load(original/'data'/f'eval_pool{b}_{sp}.npz')
            assert str(e['hash'])==fingerprint([e[k] for k in ('G','q','y')])==str(st.load(peak/'data'/f'eval_pool{b}_{sp}.npz')['hash'])
            ev[sp]=e
        preds=[]
        for r in range(6):
            key=st.key(945,b,r);job=original/'theory_full'/key
            z=st.load(original/'data'/(key+'.npz'));a=read(job/'accepted.json');cp=st.load(job/'baseline/latest.npz');pp=st.load(job/'baseline/predictions.npz')
            assert a['certified'] and (a['n'],a['pool'],a['dataset'])==(945,b,r)
            assert len(z['y'])==945 and int(z['seed'])==c['dataset_seed_base']+10000*b+94500+r
            h=fingerprint([z[k] for k in ('G','q','y')]);assert h==a['train_hash']==str(cp['train_hash'])==str(pp['train_hash']) and h not in hashes;hashes.add(h)
            Q,K,v=cp['Q'],cp['K'],cp['V'][-1];g=z['G'][:,:31,:31].astype(float);q=z['q'][:,:31].astype(float)
            obj,grad=full_grad(Q,K,v,g,q,z['y'],c['bias_free_scale'],c['lambda_nn'])
            gradrel=np.linalg.norm(grad)/max(c['lambda_nn']*a['parameter_norm'],1e-12)
            np.testing.assert_allclose(obj,a['objective'],rtol=2e-10)
            assert gradrel<c['gradient_relative'] and len(a['checks'])==2
            for check in a['checks']:
                assert check['gradient_relative']<c['gradient_relative'] and check['objective_relative_difference']<c['objective_relative'] and max(check['idg_RMS'],check['icl_RMS'])<c['prediction_RMS']
            worst=0.
            for sp,e in ev.items():
                assert str(pp[sp+'_hash'])==a['eval_hashes'][sp]==str(e['hash'])
                yhat=c['bias_free_scale']*((e['q'][:,:31].astype(float)@Q) * ((e['G'][:,:31,:31].astype(float)@v)@K)).sum(axis=1)
                worst=max(worst,float(abs(yhat-pp[sp]).max()));np.testing.assert_allclose(yhat,pp[sp],atol=1e-9,rtol=1e-10)
                if sp=='idg':preds.append(yhat)
            stats.append([float(gradrel),worst,max(x['idg_RMS'] for x in a['checks']),a['strict_pass']])
        pools.append(decomposition(preds,ev['idg']['y'])['E1_unbiased'])
    old=ROOT/'results/tables'/original.name/'per_pool.csv'
    rr=sorted((x for x in csv.DictReader(old.open()) if x['n']=='945' and x['model']=='theory_full' and x['split']=='idg'),key=lambda x:int(x['pool']))
    np.testing.assert_allclose(pools,[float(x['E1_unbiased']) for x in rr],atol=1e-11)
    result=dict(models=len(stats),pool_E1=pools,IDG_E1=np.mean(pools),max_gradient_relative=max(x[0] for x in stats),max_prediction_difference=max(x[1] for x in stats),max_perturbation_idg_RMS=max(x[2] for x in stats),strict_count=sum(int(x[3]) for x in stats))
    save_json(st.run/'original_audit.json',result);print(result,flush=True)
def run(mode):
    ridge=mode=='ridge'; st=study('ridge_paired_b8r8' if ridge else 'kqv_tau105_replica');c=st.c
    model=c['models'][0];B,R=c['B'],c['R'];vals={}
    with lock(st.run/'worker.lock',False):
        for b in range(B):
            if ridge and b<6:
                for sp in ('icl','idg'):
                    src=peak/'data'/f'eval_pool{b}_{sp}.npz';dst=st.run/'data'/src.name
                    dst.parent.mkdir(exist_ok=True)
                    if not dst.exists():shutil.copy2(src,dst)
            for n in c['ns']:
                predictions=[]
                for r in range(R):
                    key=st.key(n,b,r);parent=peak if n==900 else original
                    reuse=ridge and b<6 and r<6
                    job=(parent if reuse else st.run)/model/key
                    st.write_status('running',job=key,reused=reuse)
                    if not (job/'accepted.json').exists():
                        assert not reuse
                        for seconds in (c['first_pass_seconds'],c['recovery_cap_seconds']):
                            st.job(model,n,b,r,seconds)
                            if (job/'accepted.json').exists() or ridge:break
                    if not (job/'accepted.json').exists():continue
                    a=read(job/'accepted.json');assert a['certified']
                    pp=st.load(Path(a['predictions']) if 'predictions' in a else job/'predictions.npz')
                    assert str(pp['train_hash'])==a['train_hash']
                    ev=st.load(st.run/'data'/f'eval_pool{b}_idg.npz')
                    assert str(pp['idg_hash'])==a['eval_hashes']['idg']==str(ev['hash'])
                    predictions.append(pp['idg'])
                if len(predictions)==R:
                    vals[n,b]=decomposition(predictions,ev['y'])['E1_unbiased']
        if len(vals)!=len(c['ns'])*B:
            st.write_status('needs_diagnosis',complete_pools=len(vals));return
        by_n={str(n):[vals[n,b] for b in range(B)] for n in c['ns']}
        out=dict(pool_values=by_n,means={k:float(np.mean(v)) for k,v in by_n.items()})
        if ridge:
            delta=np.array(by_n['900'])-by_n['945']
            out.update(paired_differences=delta.tolist(),difference=delta.mean(),CI95=pool_bootstrap(delta).tolist(),positive_pools=int(sum(delta>0)),reused=72,new=56)
        else:
            out.update(CI95=pool_bootstrap(by_n['945']).tolist(),original=read(st.run/'original_audit.json')['IDG_E1'])
        save_json(st.run/'paired_results.json',out);st.write_status('complete');print(out,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='replica':audit()
    run(sys.argv[1])

