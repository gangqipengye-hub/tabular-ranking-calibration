"""Recheck this six-group session from the summary and Drive-reported NPZ digests."""
import csv, hashlib, io, json, math, statistics, zipfile
from itertools import combinations
from pathlib import Path

HOME=Path(__file__).resolve().parent
DATA=('airlines','higgs')
SEEDS=(42,102,202)
MODES=('raw','temperature','isotonic')
MODELS=('XGBoost','LightGBM','CatBoost','TabularMLP','TabularResNet','PLRResNet','GPR-Net')
PRIOR='OOF-XGBoost-Ens'


def require(cond,what):
    if not cond:
        raise ValueError(what)


def pairs(scores,measure):
    compared=reversed_count=0
    for a,b in combinations(MODELS,2):
        gap=lambda m:round(scores[a][m],12)-round(scores[b][m],12)
        sign=gap("logloss")*gap(measure)
        compared+=int(sign!=0)
        reversed_count+=int(sign<0)
    return compared,reversed_count


def audit():
    with zipfile.ZipFile(HOME/'Review_summary.zip') as z:
        require(z.testzip() is None,'CRC')
        blobs={n:z.read(n) for n in z.namelist()}
        require(len(blobs)==len(z.namelist()),'duplicate ZIP names')
    manifest=blobs.pop('SHA256SUMS.txt').decode().splitlines()
    expected={n:sha for sha,n in (line.split('  ',1) for line in manifest)}
    require(expected=={n:hashlib.sha256(b).hexdigest() for n,b in blobs.items()},'ZIP manifest')
    def load(n):return json.loads(blobs[n])
    def table(n):return list(csv.DictReader(io.StringIO(blobs[n].decode('utf8'))))
    progress=load('progress.json')
    require(progress['complete_six_groups'] and not progress['smoke'] and not any(progress['missing'].values()),'incomplete')
    inventory=json.loads((HOME/'drive_checksums.json').read_text(encoding='utf8'))
    claims={n.removesuffix('.done.json')+'.npz':load(n) for n in blobs if n.endswith('.done.json')}
    require(len(claims)==len(inventory)==80,'payload count')
    require({p:(meta['bytes'],meta['sha256']) for p,meta in claims.items()}==
            {p:(size,sha) for p,size,sha,_ in inventory},'Google Drive checksum mismatch')
    require(not any(v[-1] for v in inventory),'unexpected sharing')
    for name,sha in load('protocol.json')['files'].items():
        require(hashlib.sha256(blobs['source/'+name]).hexdigest()==sha,name)
    res=load('higgs_resolution.json')
    require(res['resolved_shard_sha256']==claims['higgs/rows.npz']['info']['source']['resolved_shard_sha256'],'resolution')
    require(hashlib.sha256(blobs['source/prepare_higgs_cache.py']).hexdigest()==res['resolver_sha256'],'resolver')
    scheduler=load(next(k for k in blobs if k.startswith('parallel_') and k.endswith('.json')))
    require(hashlib.sha256(blobs['source/parallel_fit.py']).hexdigest()==scheduler['sha256'],'scheduler')
    rankings=table('seven_model_rankings.csv')
    scores=table('scores.csv')
    means=table('three_seed_summary.csv')
    require((len(rankings),len(scores),len(means))==(18,144,48),'CSV dimensions')
    panel=[]
    for d in DATA:
        row=claims[d+'/rows.npz']
        shapes=row['info']['shape_and_hashes']
        require([shapes[k]['n'] for k in ('train','stop','cal','test')]==[9000000 if d=='airlines' else 10000000,250000,250000,500000],d)
        for s in SEEDS:
            stem=f'{d}/{s}/'
            comp=load(stem+'comparison.json')
            meta={k:claims[stem+k+'.npz'] for k in MODELS+(PRIOR,)}
            require(comp['inputs']['predictions']=={m:r['sha256'] for m,r in meta.items()},stem)
            require(all(m['split']==row['split'] and m['seed']==s and m['dataset']==d for m in meta.values()),stem)
            prior=meta[PRIOR]['info']['training']
            require(meta['GPR-Net']['info']['prior_sha256']==prior['prior_sha256'],stem)
            require([claims[stem+f'folds/fold{i}.npz']['sha256'] for i in range(5)]==prior['fold_sha256'],stem)
            for name in MODELS:
                tr=meta[name]['info']['training']
                require(tr['seed']==s and not tr['smoke'],stem+name)
                if name in MODELS[3:]:
                    require(tr['params']['batch_size']==16384 and tr['epochs_completed']==12,stem+name)
            for m in MODES:
                def matches(r):
                    return (r['dataset'],int(r['seed']),r['mode'])==(d,s,m)
                rr,=[r for r in rankings if matches(r)]
                metrics={k:v['info']['evaluation']['metrics'][m] for k,v in meta.items()}
                bymodel={r['model']:r for r in scores if matches(r)}
                require(set(bymodel)==set(meta),stem)
                for name,q in metrics.items():
                    for key in ('auc','logloss','brier','ece15','ece15_equal_mass'):
                        require(math.isclose(q[key],float(bymodel[name][key]),abs_tol=1e-13),key)
                total,rev=pairs(metrics,'ece15')
                require((total,rev)==(int(rr['comparable_pairs']),int(rr['reversed_pairs'])),stem)
                for k in ('logloss','ece15'):
                    best=min(round(metrics[name][k],12) for name in MODELS)
                    require({name for name in MODELS if round(metrics[name][k],12)==best}==set(rr[k+'_best'].split('|')),stem)
                mass_total,mass=pairs(metrics,'ece15_equal_mass')
                panel.append(dict(dataset=d,seed=s,mode=m,comparable=total,reversed_pairs=rev,
                    logloss_best=rr['logloss_best'],ece15_best=rr['ece15_best'],
                    equal_mass_comparable=mass_total,equal_mass_reversed=mass))
    for r in means:
        group=[v for v in scores if all(v[k]==r[k] for k in ('dataset','mode','model'))]
        require(len(group)==3,r['model'])
        for key in ('auc','logloss','brier','ece15','ece15_equal_mass'):
            v=[float(q[key]) for q in group]
            require(math.isclose(statistics.mean(v),float(r[key+'_mean']),abs_tol=1e-12),key)
            require(math.isclose(statistics.stdev(v),float(r[key+'_sample_sd']),abs_tol=1e-12),key)
    for n in ('progress.json','seven_model_rankings.csv','scores.csv','three_seed_summary.csv','higgs_resolution.json'):
        (HOME/n).write_bytes(blobs[n])
    with (HOME/'checked_rankings.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(panel[0]))
        w.writeheader()
        w.writerows(panel)
    print(f"PASS: {len(blobs)} summary members, 80 NPZ, {sum(r[1] for r in inventory)} bytes, 18 rankings, 144 scores, 48 aggregates.")
    for d in DATA:
        for mode in MODES:
            group=[v for v in panel if v['dataset']==d and v['mode']==mode]
            print(d,mode,[(r['reversed_pairs'],r['ece15_best'],r['equal_mass_reversed']) for r in group])
    print('Paired bootstrap reports:',len([k for k in blobs if k.endswith('bootstrap_1000.json')]))

if __name__=='__main__':
    audit()
