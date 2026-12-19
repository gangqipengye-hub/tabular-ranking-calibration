"""Post-hoc exact recurrence of the count D and the set R, without new draws."""
from pathlib import Path
import csv, json
import numpy as np
root=Path(__file__).resolve().parents[1]/"evidence"/"BINARY_V1"
def compare_sets(dataset, seed):
    base=root/dataset/str(seed)
    report=json.loads((base/'bootstrap_1000.json').read_bytes())
    summary=json.loads((base/'rank_stability.json').read_bytes())
    assert summary['inputs']==report['inputs']
    with np.load(base/'rank_draws.npz',allow_pickle=False) as f:
        items=[(k,n) for k,n in enumerate(f['models'].tolist()) if n!='OOF-XGBoost-Ens']
        assert len(items)==7 and {n for k,n in items}==set(report['primary_models'])
        i,h=np.triu_indices(7,1)
        for j,mode in enumerate(f['modes'].tolist()):
            observed=report['modes'][mode]['metrics']
            def signs(key):
                original=[observed[n][key] for k,n in items]
                draws=f[key][:,j,[k for k,n in items]]
                a=np.round(np.vstack([original,draws]),12)
                assert a.shape==(1001,7) and np.all(np.isfinite(a))
                assert not np.any(a[:,i]==a[:,h]), 'This analysis requires no ties'
                return a[:,i]<a[:,h]
            rev=signs('logloss')!=signs('ece15')
            counts=rev[1:].sum(1)
            d=int(rev[0].sum())
            assert np.bincount(counts,minlength=22).tolist()==summary['modes'][mode]['reversal_histogram']
            same_d=counts==d
            same_r=np.all(rev[1:]==rev[0],axis=1)
            assert np.all(~same_r|same_d)
            yield [dataset,seed,mode,d,int(same_d.sum()),int(same_r.sum()),int((same_d & ~same_r).sum())]

if __name__=='__main__':
    rows=[r for d in ['airlines','higgs'] for s in [42,102,202] for r in compare_sets(d,s)]
    assert len(rows)==18
    with (root/'set_recurrence.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['data','seed','mode','observed_D','same_D','same_R','same_D_different_R'])
        w.writerows(rows)
    print('Verified 18 reversal histograms against the archived rank draws.')
