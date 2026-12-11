"""Aggregate certified conditional-Q fits into an existing copy of the public data."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svdvals
from licl.analysis.evaluation.ensemble import decomposition
from licl.analysis.spectrum import prediction_jacobian


def read(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(data, run, half):
    pools = read(data/'pools.csv')
    proxy = read(data/'susceptibility_intervals.csv')
    diversity = read(data/'task_diversity.csv')
    ranks = read(data/'gauss_newton_rank_audit.csv')
    with np.load(data/'gn_positive.npz') as old:
        positive = {k:old[k] for k in old.files}
    singular = {}
    inputs = []
    if not any(row['model']=='bias_free' and float(row['tau'])==1.15 for row in pools):
        pools.extend(dict(model='bias_free', tau='1.15', pool=b, R=6,
                          dataset_ids='[0, 1, 2, 3, 4, 5]', E1_pool='') for b in range(6))
    label = 'Bias-free full KQV'
    selected = {(int(v['n']),int(v['pool']),int(v['dataset'])):v for v in ranks if v['model']==label}
    for b in range(4):
        r = next(r for n,pool,r in selected if n==990 and pool==b)
        template = dict(selected[990,b,r], tau=1.15, n=1035)
        if (1035,b,r) not in selected:
            selected[1035,b,r] = template
            ranks.append(template)
    for row in pools:
        if row['model']!='bias_free':
            continue
        tau, b = float(row['tau']), int(row['pool'])
        n = round(tau*900)
        source = half if n==450 else run
        config = json.loads((source/'config.json').read_text())
        ids = json.loads(row['dataset_ids'])
        with np.load(source/'data'/f'eval_pool{b}_idg.npz') as ev:
            target, common = ev['y'], str(ev['hash'])
        predictions = []
        for r in ids:
            path = source/'bias_free_conditional_q_v1'/f'n{n}_pool{b}_data{r}'
            meta = json.loads((path/'accepted.json').read_text())
            assert meta['certified'] and (meta['n'],meta['pool'],meta['dataset'])==(n,b,r)
            with np.load(path/'baseline/predictions.npz') as pred:
                assert common==meta['eval_hashes']['idg']==str(pred['idg_hash'])
                assert str(pred['train_hash'])==meta['train_hash']
                predictions.append(pred['idg'])
            key = (n,b,r)
            if key in selected:
                with np.load(path/'baseline/latest.npz') as cp, np.load(source/'data'/f'n{n}_pool{b}_data{r}.npz') as train:
                    assert str(cp['train_hash'])==str(train['hash'])==meta['train_hash']
                    J = prediction_jacobian('qfirst',cp,train['G'].astype(float),train['q'].astype(float),config)
                s = svdvals(J)
                tol = np.finfo(float).eps*max(J.shape)*s[0]
                rank = int(np.count_nonzero(s>tol))
                P = J.shape[1]
                entry = selected[key]
                assert P==int(entry['training_parameters'])
                name = f'qfirst_{n}_{b}_{r}'
                singular[name] = s
                positive[name] = 2*s[:rank]**2/n
                entry.update(svd_tolerance=tol,rank=rank,zero_count=P-rank,
                             zero_fraction=(P-rank)/P,rank_deficit=min(n,int(entry['independent_dof']))-rank)
        m = decomposition(predictions,target)
        row['E1_pool'] = m['E1_unbiased']
        inputs.append(dict(tau=tau,pool=b,dataset_ids=json.dumps(ids),**m))
    proxy = [row for row in proxy if row['model']!='bias_free']
    diversity = [row for row in diversity if float(row['kappa'])!=0.5]
    for tau in sorted({row['tau'] for row in inputs}):
        group = [row for row in inputs if row['tau']==tau]
        e0 = np.array([row['E0_corrected'] for row in group])
        e1 = np.array([row['E1_unbiased'] for row in group])
        B = len(group)
        index = np.array(list(itertools.product(range(B), repeat=B)))
        def field(a,b):
            return (1+b/a)/tau
        lo,hi = np.quantile(field(e0[index].mean(1),e1[index].mean(1)),[.025,.975])
        proxy.append(dict(model='bias_free',tau=tau,B=B,estimate=field(e0.mean(),e1.mean()),
                          bootstrap_lower=lo,bootstrap_upper=hi,pool_sample_sd=np.std(field(e0,e1),ddof=1)))
        if tau in (1.,1.05,1.1):
            lo,hi = np.quantile(e1[index].mean(1),[.025,.975])
            diversity.extend(dict(kappa=.5,tau=tau,pool=x['pool'],R=x['R'],E1_pool=x['E1_unbiased'],
                                  ci_low=lo,ci_high=hi) for x in group)
    assert sum(len(json.loads(x['dataset_ids'])) for x in inputs)==452
    assert len(singular)==len(selected), set(selected)-{tuple(map(int,k.split('_')[1:])) for k in singular}
    write(data/'pools.csv', pools)
    write(data/'susceptibility_intervals.csv', proxy)
    write(data/'bias_free_proxy_inputs.csv', inputs)
    write(data/'task_diversity.csv', diversity)
    write(data/'gauss_newton_rank_audit.csv', ranks)
    np.savez_compressed(data/'gn_positive.npz', **positive)
    np.savez_compressed(data/'bias_free_jacobian_singular_values.npz', **singular)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('data','run','half'):
        parser.add_argument('--'+arg,type=Path,required=True)
    options = parser.parse_args()
    aggregate(options.data,options.run,options.half)
