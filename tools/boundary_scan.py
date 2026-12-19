"""Audit every one-step shift for both recorded coarse grids against signed errors."""
import csv, itertools, json
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1]/"evidence"/"BINARY_V1"
rows=[]
for d,s in itertools.product(('airlines','higgs'),(42,102,202)):
    obj=json.loads((root/d/str(s)/"bootstrap_1000.json").read_bytes())
    for mode,q in obj['modes'].items():
        for k in (5,3):
            grids=[v for v in q['boundaries'] if len(v['cut_numerators_over_15'])==k-1]
            ref,=[v for v in grids if v['equal_width']]
            assert len(grids)==2*(k-1)+1
            def audit(g):
                cuts=[0,*g['cut_numerators_over_15'],15]
                assert g['comparable']==21
                for model,obs in g['ece'].items():
                    errors=q['metrics'][model]['bin_errors']
                    val=sum(abs(sum(errors[l:h])) for l,h in zip(cuts,cuts[1:]))/obj['n_test']
                    assert abs(val-obs)<1e-13
                ordered=sorted(g['ece'],key=g['ece'].get)
                assert g['ranking']==[[m] for m in ordered]
                loss=lambda m:round(q['metrics'][m]['logloss'],12)
                R={tuple(sorted((a,b))) for a,b in itertools.combinations(ordered,2) if loss(a)>loss(b)}
                assert R=={tuple(sorted(p)) for p in g['reversed_pairs']}
                assert len(R)==g['reversals']
                return ordered[0],R
            leader,R=audit(ref)
            for g in grids:
                if g['equal_width']:continue
                new,Q=audit(g)
                delta=[(i+1,a,b) for i,(a,b) in enumerate(zip(ref['cut_numerators_over_15'],g['cut_numerators_over_15'])) if a!=b]
                assert len(delta)==1 and abs(delta[0][1]-delta[0][2])==1
                names=lambda pairs:'|'.join('/'.join(p) for p in sorted(pairs))
                rows.append([d,s,mode,k,*delta[0],leader,new,len(R),len(Q),names(R-Q),names(Q-R)])
assert len(rows)==216
for k in [5,3]:
    changes=[r for r in rows if r[3]==k and r[7]!=r[8]]
    fixed=[r for r in changes if r[9]==r[10]]
    print(k,'bins:',len(changes),'leader changes',dict(Counter(r[2] for r in changes)),'fixed D:',len(fixed))
    if k==5:
        assert len(changes)==28 and len(fixed)==2
        for r in fixed:print(r)
with (root/'boundary_scan.csv').open('w',encoding='utf8',newline='') as f:
    out=csv.writer(f)
    out.writerow('data seed mode bins cut_index old_numerator new_numerator leader new_leader D new_D lost_pairs added_pairs'.split())
    out.writerows(rows)
