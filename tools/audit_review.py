"""Review diagnostics. Read the original six result folders, write to results.
Run: python -B tools/audit_review.py. Python 3.10+, NumPy.
These are descriptive reviewer checks. No retraining or additional bootstrap sampling.
"""
import csv, hashlib, itertools, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np

source=Path(__file__).resolve().parents[1]
out=source/'results'
out.mkdir(exist_ok=True)
root=source/'evidence/BINARY_V1'
seeds = [42,102,202]
datasets = ['airlines','higgs']
modes = ['raw','temperature','isotonic']
rules = ['ece15','ece15_equal_mass','ece15_equal_mass_keep_ties']
prior = 'OOF-XGBoost-Ens'
def save(name, rows):
    with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def read(name):
    with (root/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_bytes())
def loss(p,q):return -q*math.log(p)-(1-q)*math.log(1-p)
def logit(p):return math.log(p/(1-p))
def group(k):
    return 'hybrid' if k=='GPR-Net' else 'tree' if k in ['XGBoost','LightGBM','CatBoost'] else 'neural'
def mask_sets(n,d):
    # Every permutation assigns each log-loss position a unique ECE rank.
    pairs=list(itertools.combinations(range(n),2))
    masks=[sum((int(p[i]>p[j])<<t) for t,(i,j) in enumerate(pairs))
           for p in itertools.permutations(range(n))]
    return [m for m in masks if m.bit_count()==d]
def geometry(n,counts):
    # Conditionally uniform permutations provide a combinatorial yardstick only.
    # It is not an inferential null model for three highly related model fits.
    a,b,c=[mask_sets(n,d) for d in counts]
    two=Counter(x&y for x in a for y in b)
    dist=Counter()
    for mask,multiplicity in two.items():
        for z in c: dist[(mask&z).bit_count()]+=multiplicity
    N=len(a)*len(b)*len(c)
    assert sum(dist.values())==N
    return {'choices':list(map(len,[a,b,c])),'total':N,'intersection_histogram':dict(sorted(dist.items())),
            'mean':sum(k*v for k,v in dist.items())/N,'no_overlap_fraction':dist[0]/N,
            'at_least_12_fraction':sum(v for k,v in dist.items() if k>=12)/N}
panels={(t['data'],int(t['seed']),t['mode']):t for t in read('panels')}
details={(t['data'],int(t['seed']),t['mode'],tuple(sorted([t['a'],t['b']]))):int(t['resample_reversals']) for t in read('pair_details')}
rec={(t['data'],int(t['seed']),t['mode']):t for t in read('set_recurrence')}
constant=[]; binning=[]; stable=[]; partial=[]; stats={}; directional={}; CIs=[]
order0={}
for d in datasets:
    meta=load(root/d/'rows.done.json')['info']['shape_and_hashes']
    train,cal,test=(meta[k]['positive']/meta[k]['n'] for k in ('train','cal','test'))
    assert -3 < math.log(logit(train)/logit(cal)) < 3
    for m in modes:
        # A constant score has one occupied equal-width bin. Optimal in-sample
        # temperature for a constant logit is feasible here. The same calibration
        # rate is fitted by isotonic regression. No model/test refit is performed.
        p=train if m=='raw' else cal
        selected=[t for t in read('scores') if t['dataset']==d and t['mode']==m and t['primary']=='True']
        assert len(selected)==21
        ece_min=min(float(t['ece15']) for t in selected)
        ll_max=max(float(t['logloss']) for t in selected)
        assert abs(p-test)<ece_min and loss(p,test)>ll_max
        constant.append(dict(task=d,mode=m,constant_prediction=p,test_rate=test,ECE=abs(p-test),best_candidate_ECE=ece_min,log_loss=loss(p,test),worst_candidate_loss=ll_max,AUC=0.5))
        R={rule:[] for rule in rules}
        for s in seeds:
            folder=root/d/str(s)
            rep=load(folder/'bootstrap_1000.json')
            assert rep['n_test']==500000 and rep['bootstrap']['n_boot']==1000
            M=rep['modes'][m]['metrics']
            names=sorted([n for n in M if n!=prior],key=lambda n:round(M[n]['logloss'],12))
            assert len(names)==7
            if d not in order0:order0[d]=names
            assert names==order0[d]
            assert names==sorted(names,key=lambda n:-M[n]['auc'])==sorted(names,key=lambda n:M[n]['brier'])
            for rule in rules:
                assert len({round(M[n][rule],12) for n in names})==7
                R[rule].append({(a,b) for a,b in itertools.combinations(names,2) if round(M[a][rule],12)>round(M[b][rule],12)})
            if d=='airlines' and m=='raw':
                assert names[0]==min(names,key=lambda n:M[n]['ece15'])=='GPR-Net'
            with np.load(folder/'rank_draws.npz',allow_pickle=False) as f:
                j=f['modes'].tolist().index(m)
                idx=[f['models'].tolist().index(n) for n in names]
                L=np.round(f['logloss'][:,j,idx],12)
                E=np.round(f['ece15'][:,j,idx],12)
                eraw=f['ece15'][:,j,idx]
            i,k=np.triu_indices(7,1)
            P=panels[d,s,m]; rec0=rec[d,s,m]
            a,b=names.index(P['ece_leader']),names.index(P['runner'])
            delta=eraw[:,b]-eraw[:,a]
            ci=np.quantile(delta,[.025,.975])
            assert np.allclose(ci,[float(P['lo']),float(P['hi'])],rtol=0,atol=1e-14)
            CIs.append((d,s,m,ci.tolist()))
            if d=='higgs' and s==102 and m=='raw':
                stats['lowest_tail']={'nonpositive_draws':int((delta<=0).sum()),'ordered_values_16_36':np.sort(delta)[[15,35]].tolist(),'percentiles':ci.tolist()}
            obs=np.array([(names[x],names[y]) in R['ece15'][-1] for x,y in zip(i,k)])
            assert int(obs.sum())==int(P['reversed'])
            assert np.all(L[:,i]!=L[:,k]) and np.all(E[:,i]!=E[:,k])
            flips=(L[:,i]<L[:,k])!=(E[:,i]<E[:,k])
            keep_direction=(L[:,i]<L[:,k])&(E[:,i]>E[:,k])
            for col,(x,y) in enumerate(zip(i,k)):
                n1,n2=names[x],names[y]
                assert details[d,s,m,tuple(sorted([n1,n2]))]==int(flips[:,col].sum())
                directional[d,s,m,n1,n2]=int(keep_direction[:,col].sum())
                if d=='airlines' and s==42 and m=='isotonic' and {n1,n2}=={'PLRResNet','CatBoost'}:
                    assert obs[col]
                    stats['direction_example']={'preferred_by_loss':n1,'preferred_by_ECE':n2,
                        'reversed':int(flips[:,col].sum()),'original_direction':int(keep_direction[:,col].sum())}
            hits=flips.sum(1)==obs.sum()
            inter=(flips&obs).sum(1); union=(flips|obs).sum(1)
            J=inter/union
            assert int(hits.sum())==int(rec0['same_D']) and int((J==1).sum())==int(rec0['same_R'])
            partial.append(dict(task=d,seed=s,mode=m,D=int(obs.sum()),same_D=int(hits.sum()),same_R=int((J==1).sum()),
                    median_retained=float(np.median(inter)),median_retained_given_same_D=float(np.median(inter[hits])),
                    median_J=float(np.median(J)),mean_J=float(np.mean(J)),median_J_given_same_D=float(np.median(J[hits]))))
        for rule in rules:
            sets=R[rule]; common=set.intersection(*sets)
            binning.append(dict(task=d,mode=m,estimator=rule,D42=len(sets[0]),D102=len(sets[1]),D202=len(sets[2]),
                    common=len(common),any=len(set.union(*sets)),common_pairs='|'.join('/'.join(t) for t in sorted(common))))
            if rule=='ece15':
                for n1,n2 in sorted(common):
                    counts=[directional[d,s,m,n1,n2] for s in seeds]
                    stable.append(dict(task=d,mode=m,preferred_by_loss=n1,preferred_by_ECE=n2,
                        family1=group(n1),family2=group(n2),kept42=counts[0],kept102=counts[1],kept202=counts[2],minimum=min(counts)))
assert sum(lo<=0<=hi for _,_,_,(lo,hi) in CIs)==17
assert len(partial)==18 and len(constant)==6 and len(stable)==37
stats['same_direction_counts']={}
for d,m in itertools.product(datasets,modes):
    vals=[t['minimum'] for t in stable if t['task']==d and t['mode']==m]
    stats['same_direction_counts'][d+'_'+m]=[len(vals)]+[sum(x>=k for x in vals) for k in [900,950,975]]
stats['columns']=['all_common','min_ge_900','min_ge_950','min_ge_975']
stats['airlines_raw_condition_on_common_leader']=geometry(6,[13,13,13])
stats['higgs_isotonic']=geometry(7,[7,10,9])
for f,r in [('constant_control',constant),('binning_overlap',binning),('joint_direction',stable),('set_overlap',partial)]:save(f,r)
(out/'diagnostics.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
print(json.dumps(stats,indent=2))
