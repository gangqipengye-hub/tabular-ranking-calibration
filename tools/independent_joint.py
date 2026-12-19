"""Independent cross-seed audit of archived results; never imports either scoring pipeline.

Run from the revision folder after all score arrays and tables have been produced:
    python -B tools/independent_joint.py
Requires only Python 3.11+, NumPy, observed scores.csv, and the files under results/.
The paired test and calibration samples are reused as saved. No model is fitted.
"""
from pathlib import Path
import csv, hashlib, itertools, json, math, os, sys
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np

REV=Path(__file__).resolve().parents[1]
QA=REV/'qa'
QA.mkdir(exist_ok=True)
R=REV/'results'
DATA=('airlines','higgs')
SEEDS=(42,102,202)
MODELS=('XGBoost','LightGBM','CatBoost','TabularMLP','TabularResNet','PLRResNet','GPR-Net')
PAIRS=tuple(itertools.combinations(MODELS,2))
MODES=('raw','temperature','isotonic','temperature_refit','isotonic_refit')
COLUMNS=('raw_ll','raw_ece','fixed_t_ll','fixed_t_ece','fixed_i_ll','fixed_i_ece',
         'refit_t_ll','refit_t_ece','refit_i_ll','refit_i_ece','temperature')
N=1000
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))
def key_index(row):
    return row['dataset'],row['variant']
def require(ok,msg):
    if not ok:raise ValueError(msg)
def table(name,keys,n):
    arr=rows(R/(name+'.csv'))
    indexed={key_index(t)+tuple(t[x] for x in keys):t for t in arr}
    require(n==len(arr)==len(indexed),f'{name} keys')
    return indexed
def q(values):
    # Inverse empirical CDF, rank ceil(B*p). Always B=1000.
    require(len(values)==1000,'incorrect sample size')
    seq=sorted(values)
    return {'q025':seq[24],'median':seq[499],'q975':seq[974]}
def median(values):
    return sorted(values)[499]
def field_check(key,row,expected):
    reserved={'dataset','seed','variant','a','b','reference'}
    require(set(row)-reserved==set(expected),f'{key} {set(row)-reserved} vs {set(expected)}')
    for k,v in expected.items():
        if isinstance(v,str):
            require(v==row[k],f'{key}: {k}, expected {v}, got {row[k]}')
        else:
            require(math.isclose(v,float(row[k]),abs_tol=1e-12,rel_tol=0),f'{key}: {k}, expected {v}, got {row[k]}')
    return len(expected)
def read_input():
    observed={}
    for row in rows(REV/'evidence/BINARY_V1/scores.csv'):
        if row['model'] not in MODELS:continue
        require(row['primary'].lower()=='true' and row['smoke'].lower()=='false','not main run')
        key=row['dataset'],int(row['seed']),row['mode'],row['model']
        require(key not in observed,'duplicate observation')
        observed[key]=(round(float(row['logloss']),12),round(float(row['ece15']),12))
    require(len(observed)==126,'expected 126 observed main model rows')
    fast={}; alternative={}; edge_counts={}
    for d,s,m in itertools.product(DATA,SEEDS,MODELS):
        parts=[]
        for suffix,ncol in [('fixed',6),('refit',5)]:
            a=np.load(R/d/str(s)/(m+'_'+suffix+'.npy'),allow_pickle=False)
            require(a.shape==(N,ncol) and np.isfinite(a).all(),f'{d} {s} {m} {suffix}')
            parts.append(a)
        a=np.column_stack(parts)
        require(np.all(a[:,:10]>=0) and np.all(a[:,1:10:2]<=1),'invalid score')
        require(np.all((a[:,10]>0)&(a[:,10]<=math.exp(3)+1e-12)),'temperature out of bounds')
        scipy=np.load(R/d/str(s)/(m+'_iso_scipy.npy'),allow_pickle=False)
        require(scipy.shape==(N,3) and np.isfinite(scipy).all(),'invalid SciPy score array')
        alternative[d,s,m]=a.copy()
        a[:,8:10]=scipy[:,:2]
        fast[d,s,m]=a
        edge_counts[d,s,m]=scipy[:,2]
    return observed,fast,alternative,edge_counts
def panel(values):
    """Instead of products of differences, compare two strict preference relations."""
    losses={m:values[m][0] for m in MODELS}
    eces={m:values[m][1] for m in MODELS}
    lt=min(losses.values())
    et=min(eces.values())
    best_loss=frozenset(m for m in MODELS if losses[m]==lt)
    best_ece=frozenset(m for m in MODELS if eces[m]==et)
    directional={}
    tie=False
    for pair in PAIRS:
        m,k=pair
        if losses[m]==losses[k] or eces[m]==eces[k]:
            tie=True
            continue
        first=m if losses[m]<losses[k] else k
        second=m if eces[m]<eces[k] else k
        if first!=second:directional[pair]=(first,second)
    return directional,best_ece,best_loss,tie
def see(values):
    parts=[panel(v) for v in values]
    common=set.intersection(*(set(a[0]) for a in parts))
    directions={p:tuple(a[0][p] for a in parts) for p in common}
    return directions,tuple(a[1] for a in parts),tuple(a[2] for a in parts),any(a[3] for a in parts)
def rankings(p):
    # Include all pairwise ties in comparisons between numerical implementations.
    return tuple((float(p[x])>float(p[y]))-(float(p[x])<float(p[y])) for x,y in PAIRS)
def compare_reference(fast):
    raw=json.loads((R/'refit_reference.json').read_bytes())
    refs={(t['dataset'],t['seed'],t['draw'],t['model']):np.array(t['values']) for t in raw}
    expected={(d,s,0,m) for d,s,m in itertools.product(DATA,SEEDS,MODELS)}
    expected.update((d,102,b,'GPR-Net') for d,b in itertools.product(DATA,(499,999)))
    require(len(raw)==46 and set(refs)==expected,'wrong reference rows')
    errors=[]; flagged=[]
    for (d,s,b,m),ref in refs.items():
        arr=fast[d,s,m][b]
        diff=abs(ref-arr)
        errors.append(diff)
        for i,z in enumerate(diff):
            if z>(1e-10 if i<6 else 1e-6):
                ranks=sorted(float(refs[d,s,b,name][i]) for name in MODELS if (d,s,b,name) in refs)
                flagged.append({'dataset':d,'seed':s,'draw':b,'model':m,'column':COLUMNS[i],
                    'reference':float(ref[i]),'accelerated':float(arr[i]),'abs_error':float(z),
                    'nearest_other_reference_value_difference':min((abs(t-float(ref[i])) for t in ranks if t!=ref[i]),default=None)})
    maxima=np.max(errors,axis=0)
    changed=[];full=partial=0
    for d,s,b in sorted({a[:3] for a in refs}):
        for col in range(10):
            compared={m:round(float(fast[d,s,m][b,col]),12) for m in MODELS}
            original=dict(compared)
            for m in MODELS:
                if (d,s,b,m) in refs:original[m]=round(float(refs[d,s,b,m][col]),12)
            if b==0:full+=1
            else:partial+=1
            if rankings(original)!=rankings(compared):changed.append([d,s,b,COLUMNS[col]])
    return {'rows':len(refs),'scalars':int(np.size(errors)),
            'thresholds_are_audit_flags_only':{'fixed':1e-10,'refit':1e-6},'numerical_flags':flagged,
            'max_abs_error':dict(zip(COLUMNS,maxima.tolist())),
            'complete_seven_model_rankings_checked':full,'single_GPR_substitutions_checked':partial,
            'rank_changes_at_12_decimals':changed,
            'note':'For draws 499 and 999 only GPR-Net has a reference, so all other candidates stay at the accelerated scores.'}
def main():
    observed,fast,alternative,edge_counts=read_input()
    reference=compare_reference(fast)
    print('reference',reference,flush=True)
    tables=table('joint_summary',(),10)
    leads=table('joint_leaders',('seed',),30)
    pairs=table('joint_pairs',('a','b'),210)
    contrasts=table('joint_contrasts',('reference',),12)
    pav={t['dataset']:t for t in rows(R/'pav_sensitivity.csv')}
    report={'reference':reference,'alternative_integer_pav_reference':compare_reference(alternative),
            'panels':{},'comparisons':{},'pav':{}}
    nchecked=0
    for d in DATA:
        previous={}
        for j,variant in enumerate(MODES):
            mode=variant.replace('_refit','')
            key=d,variant
            obs=[{m:observed[d,s,mode,m] for m in MODELS} for s in SEEDS]
            baseline,be,bl,tied=see(obs)
            require(not tied,'observed tie')
            arr={(s,m):np.round(fast[d,s,m][:,2*j:2*j+2],12).tolist() for s,m in itertools.product(SEEDS,MODELS)}
            all_rows=[]
            for b in range(N):
                all_rows.append(see([{m:arr[s,m][b] for m in MODELS} for s in SEEDS]))
            common=[set(z[0]) for z in all_rows]
            counts=list(map(len,common))
            dirs=[{p for p,x in z[0].items() if baseline.get(p)==x} for z in all_rows]
            tied=sum(z[3] for z in all_rows)
            wrong=sum(sum(len(set(t))!=1 for t in z[0].values()) for z in all_rows)
            intersect=[len(c.intersection(baseline)) for c in common]
            retained=[]
            for idx,s in enumerate(SEEDS):
                nlead=sum(bool(z[1][idx]&be[idx]) for z in all_rows)
                nloss=sum(bool(z[2][idx]&bl[idx]) for z in all_rows)
                retained.append(nlead)
                k=key+(str(s),)
                nchecked+=field_check(k,leads[k],dict(leader=next(iter(be[idx])),retention=nlead,loss_retention=nloss))
            summary=dict(observed=len(baseline),**q(counts),mean=sum(counts)/N,zero=counts.count(0),
                         exact=sum(c==set(baseline) for c in common),
                         median_intersection=median(intersect),
                         jointly_directional_median=median([len(z) for z in dirs]),any_tied_draws=tied,
                         mean_undirected_minus_aligned=wrong/N,expected_leader_seeds=sum(retained)/N)
            nchecked+=field_check(key,tables[key],summary)
            report['panels'][d+'_'+variant]=dict(**summary,retaining_leader_by_seed=retained)
            for p in PAIRS:
                k=key+p
                nchecked+=field_check(k,pairs[k],dict(observed_common=int(p in baseline),
                    common_draws=sum(p in c for c in common),same_direction_as_observed=sum(p in x for x in dirs)))
            for prior in (['raw', mode] if variant.endswith('_refit') else ['raw'] if variant!='raw' else []):
                earlier=previous[prior]
                shift=[len(c)-len(z[0]) for c,z in zip(common,earlier)]
                changed_sets=sum(c!=set(z[0]) for c,z in zip(common,earlier))
                leaders=sum(a!=b for x,y in zip(all_rows,earlier) for a,b in zip(x[1],y[1]))
                k=key+(prior,)
                diff=dict(**q(shift),decreases=sum(t<0 for t in shift),same=shift.count(0),
                    increases=sum(t>0 for t in shift),changed_sets=changed_sets,changed_leaders=leaders)
                nchecked+=field_check(k,contrasts[k],diff)
                report['comparisons']['_'.join(k)]=diff
            if variant=='isotonic_refit':
                alt={(s,m):np.round(alternative[d,s,m][:,8:10],12).tolist() for s in SEEDS for m in MODELS}
                by_draw=[see([{m:alt[s,m][b] for m in MODELS} for s in SEEDS]) for b in range(N)]
                alt_n=[len(z[0]) for z in by_draw]
                keys=[(d,s,m) for s in SEEDS for m in MODELS]
                delta_ll=[abs(alternative[k][:,8]-fast[k][:,8]) for k in keys]
                delta_ec=[abs(alternative[k][:,9]-fast[k][:,9]) for k in keys]
                shifted=[(k,b) for k,delta in zip(keys,delta_ec) for b in np.flatnonzero(delta>1e-10)]
                check=dict(model_draws=N*len(keys),loss_max=float(np.max(delta_ll)),ece_max=float(np.max(delta_ec)),
                  ece_diff_above_1e_10=len(shifted),away_from_cut=sum(edge_counts[k][b]==0 for k,b in shifted),
                  changed_leaders=sum(j!=k for x,y in zip(by_draw,all_rows) for j,k in zip(x[1],y[1])),
                  changed_common=sum(x!=y for x,y in zip(alt_n,counts)),
                  integer_median=median(alt_n),integer_zero=alt_n.count(0))
                check['away_from_cut']=int(check['away_from_cut'])
                nchecked+=field_check((d,'pav'),pav[d],check)
                report['pav'][d]=dict(**check,
                  changed_pair_sets=sum(set(x[0])!=set(y[0]) for x,y in zip(by_draw,all_rows)),
                  changed_ece_rankings=sum(rankings({m:alt[s,m][b][1] for m in MODELS}) !=
                      rankings({m:arr[s,m][b][1] for m in MODELS}) for s in SEEDS for b in range(N)))
            previous[variant]=all_rows
    report.update(checked_cells=nchecked,checked_rows=264,arrays=126)
    errors=list(reference['max_abs_error'].values())
    ok=not reference['rank_changes_at_12_decimals'] and max(errors[:6])<1e-10 and max(errors[6:])<1e-6
    report['tables']='PASS'
    report['status']='PASS' if ok else 'CHECK REFERENCE DIFFERENCES'
    report['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
          [R/'joint_summary.csv',R/'joint_contrasts.csv',R/'joint_leaders.csv',R/'joint_pairs.csv',R/'refit_reference.json',R/'pav_sensitivity.csv']}
    (QA/'independent_joint.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(report['status'],nchecked,'values matched in 264 rows',flush=True)
    if not ok:sys.exit(1)
if __name__=='__main__':main()
