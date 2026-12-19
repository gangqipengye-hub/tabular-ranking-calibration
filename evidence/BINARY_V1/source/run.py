"""Resumable binary benchmark follow-up. No network or training on import."""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

import numpy as np

BASE = Path(__file__).resolve().parent
SEEDS = (42, 102, 202)
PRIMARY = ('XGBoost', 'LightGBM', 'CatBoost', 'TabularMLP', 'TabularResNet', 'PLRResNet', 'GPR-Net')
OOF = 'OOF-XGBoost-Ens'
ORDER = ('XGBoost', 'TabularMLP', OOF, 'GPR-Net', 'TabularResNet', 'PLRResNet', 'CatBoost', 'LightGBM')
SPLITS = ('train', 'stop', 'cal', 'test')
VAL = SPLITS[1:]
FILES = ('run.py', 'data_pipeline.py', 'trainers.py', 'scoring.py')
NAMES = ('airlines', 'higgs')
SCHEMA = 'binary-v1'
def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def simple(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))

def js(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, default=simple, indent=2)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def file_hash(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def arr_hash(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.dtype.str,a.shape)).encode())
    h.update(memoryview(a).cast('B'))
    return h.hexdigest()

def atomic(p, b):
    """Stage beside destination, close/fsync before rename. Verify final bytes on readback."""
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp = p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.part')
    try:
        with tmp.open('xb') as f:
            f.write(b)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
        if file_hash(p) != digest(b):
            raise OSError(f'Readback failed: {p}')
    finally:
        if tmp.is_file():
            tmp.unlink()

def put_json(p, obj):
    atomic(p, (js(obj)+'\n').encode('utf8'))

def get_json(p):
    return json.loads(p.read_text(encoding='utf8'))

def done(p, expected):
    """A missing commit is resumable. Never silently overwrite a corrupt committed result."""
    mark = p.with_suffix('.done.json')
    if not mark.exists():
        return None
    rec = get_json(mark)
    if any(rec.get(k)!=v for k,v in expected.items()):
        raise RuntimeError(f'Incompatible metadata for {p}. Use the matching scripts or a new output directory.')
    if not p.is_file() or file_hash(p)!=rec['sha256']:
        raise RuntimeError(f'Bad or missing payload {p}. Restore it or move the pair aside, including {mark.name}.')
    return rec
def commit(p, arrays, expected, info):
    if p.with_suffix('.done.json').exists():
        raise FileExistsError(p)
    if any(np.asarray(v).dtype.hasobject for v in arrays.values()):
        raise ValueError('Object arrays not permitted')
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    content = buf.getvalue()
    meta = dict(expected, info=info, sha256=digest(content), bytes=len(content), time=now())
    js(meta)
    atomic(p,content)
    put_json(p.with_suffix('.done.json'),meta)
    print(f'[saved] {p.parent.parent.name}/{p.parent.name}/{p.name}  {len(content)/1e6:.1f} MB',flush=True)
    return meta

def read_arrays(p, keys=None):
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in (z.files if keys is None else keys)}

def versions():
    result = {'python':platform.python_version()}
    for p in ('numpy','scipy','pandas','scikit-learn','pyarrow','torch','xgboost','lightgbm','catboost','huggingface-hub'):
        try: result[p]=version(p)
        except PackageNotFoundError: result[p]=None
    return result

def identity(name, seed=None, model=None):
    return {'schema':SCHEMA,'dataset':name,'seed':seed,'model':model}

def split_manifest(name, data, smoke):
    arrays, desc = {}, {}
    for split in SPLITS:
        x,y,idx=data[split]
        if not (x.ndim==2 and y.ndim==idx.ndim==1 and len(x)==len(y)==len(idx)
                and np.issubdtype(idx.dtype,np.integer) and set(np.unique(y))=={0,1}):
            raise ValueError(f'Bad shape, IDs or labels: {split}')
        if not np.isfinite(x).all():
            raise ValueError(f'Nonfinite {split} features')
        desc[split] = dict(n=len(y),positive=int(y.sum()),columns=x.shape[1],
                           X_sha256=arr_hash(x),y_sha256=arr_hash(y),ids_sha256=arr_hash(idx))
        arrays['id_'+split]=idx
        arrays['y_'+split]=y
    allids=np.concatenate([arrays['id_'+s] for s in SPLITS])
    allids.sort()
    if np.any(allids[1:]==allids[:-1]):
        raise ValueError('Overlapping row IDs in train / early stop / calibration / test')
    if not smoke and name in NAMES:
        n,d=(9000000,18) if name=='airlines' else (10000000,28)
        if [data[s][0].shape for s in SPLITS]!=[(nr,d) for nr in [n,250000,250000,500000]]:
            raise ValueError('Unexpected dataset dimensions')
    return arrays,desc

def split_record(root,name,data,smoke):
    rows, desc=split_manifest(name,data,smoke)
    exp=dict(identity(name),split=digest(js(desc).encode()),smoke=smoke)
    p=root/name/'rows.npz'
    if not done(p,exp):
        commit(p,rows,exp,{'shape_and_hashes':desc,'source':data['meta']})
    return exp['split']

def verify_vec(z,n,context):
    a=np.asarray(z)
    if a.shape!=(n,) or a.dtype.kind!='f' or not np.isfinite(a).all():
        raise ValueError(f'{context}: invalid logit vector {a.shape}, dtype={a.dtype}')
    return np.ascontiguousarray(a)

def check_env(smoke):
    import torch
    if smoke:
        torch.set_num_threads(2)
        return {'device':'cpu','gpu':'synthetic-only'}
    if not torch.cuda.is_available():
        raise RuntimeError('GPU not available. This job will not fall back to CPU.')
    gpu=torch.cuda.get_device_name(0)
    if 'A100' not in gpu.upper():
        raise RuntimeError(f'Expected A100, got {gpu}. No full training started.')
    import xgboost, lightgbm, catboost
    if not xgboost.build_info().get('USE_CUDA',False):
        raise RuntimeError('XGBoost has no CUDA support')
    if int(xgboost.__version__.split('.')[0])<2:
        raise RuntimeError('Use XGBoost >= 2')
    return dict(device='cuda', gpu=gpu, cuda=torch.version.cuda,
                vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                driver=subprocess.getoutput('nvidia-smi --query-gpu=driver_version --format=csv,noheader'))

def prior_hash(z):
    return digest(js({s:arr_hash(z[s]) for s in SPLITS}).encode())

def build_prior(folder,name,seed,data,split,hw,smoke,run):
    from sklearn.model_selection import StratifiedKFold
    from trainers import train_fold
    y=data['train'][1]
    kf=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
    z={s:np.zeros(len(data[s][1]),np.float32) for s in SPLITS}
    assignment=np.full(len(y),-1,np.int8)
    records=[]
    for fold,(tr,ho) in enumerate(kf.split(data['train'][0],y)):
        p=folder/'folds'/f'fold{fold}.npz'
        exp=dict(identity(name,seed,'prior-fold'),fold=fold,split=split,
                 train_idx_sha256=arr_hash(tr),hold_idx_sha256=arr_hash(ho))
        rec=done(p,exp)
        if rec:
            print(f'[reuse] {name} {seed} fold {fold+1}/5',flush=True)
            a=read_arrays(p)
            if not np.array_equal(a['hold_idx'],ho):raise ValueError('OOF order changed')
        else:
            start=time.monotonic()
            print(f'[fit] {name} {seed} fold {fold+1}/5',flush=True)
            a,info=train_fold(data,seed,fold,tr,ho,device=hw['device'],smoke=smoke)
            for s in ('hold',)+VAL:
                a[s]=verify_vec(a[s],len(ho) if s=='hold' else len(data[s][1]),s)
            a['hold_idx']=ho.astype(np.int32)
            rec=commit(p,a,exp,dict(training=info,session=run,seconds=time.monotonic()-start))
        if np.any(assignment[ho]!=-1):raise ValueError('Overlapping OOF folds')
        assignment[ho]=fold
        z['train'][ho]=a['hold']
        for s in VAL:z[s]+=a[s]
        records.append(rec['sha256'])
        del a
        gc.collect()
    if np.any(assignment<0):raise ValueError('Incomplete OOF')
    for s in VAL:z[s]/=5
    return z,dict(fold_sha256=records,fold_map_sha256=arr_hash(assignment),
                  prior_sha256=prior_hash(z),pooling='arithmetic mean of five margins, then sigmoid')

def metrics(data,pred):
    from scoring import score
    logits={'z_'+s:verify_vec(pred[s],len(data[s][1]),s) for s in VAL}
    probs,stats=score(data['cal'][1],logits['z_cal'],data['test'][1],logits['z_test'])
    for mode in ('raw','temperature','isotonic'):
        p=verify_vec(probs[mode],len(logits['z_test']),mode)
        if p.min()<0 or p.max()>1:raise ValueError('Bad probability')
        logits['p_'+mode]=p
    return logits,stats

def fit_group(root,cache,name,seed,requested,hw,run,smoke):
    from data_pipeline import load_data
    folder=root/name/str(seed)
    print(f'\n[group] {name} / {seed}',flush=True)
    rows=done(root/name/'rows.npz',dict(identity(name),smoke=smoke))
    split=rows['split'] if rows else None
    def have(m):
        return done(folder/(m+'.npz'),dict(identity(name,seed,m),split=split))
    pending=[m for m in requested if not have(m)]
    if not pending:
        fold_digests=have(OOF)['info']['training']['fold_sha256']
        for k,h in enumerate(fold_digests):
            f=done(folder/'folds'/f'fold{k}.npz',dict(identity(name,seed,'prior-fold'),split=split,fold=k))
            if not f or f['sha256']!=h:raise RuntimeError('Incomplete or altered OOF archive')
        print('[reuse] all requested predictions verified',flush=True)
        return []
    print('Pending:',pending,flush=True)
    from trainers import train_model
    data=load_data(name,cache,smoke=smoke)
    split=split_record(root,name,data,smoke)
    prior=None
    errors=[]
    for model in pending:
        try:
            print(f'[fit] {name} seed {seed} {model} {now()}',flush=True)
            start=time.monotonic()
            dep=None
            if model in (OOF,'GPR-Net','UnitGate'):
                if prior is None:
                    prior,prior_info=build_prior(folder,name,seed,data,split,hw,smoke,run)
                if model!=OOF:
                    ref=have(OOF)
                    if not ref or ref['info']['training']['prior_sha256']!=prior_info['prior_sha256']:
                        raise RuntimeError('Independent prior missing or inconsistent')
                    dep=prior_info['prior_sha256']
            if model==OOF:
                pred=prior
                info=prior_info
            else:
                pred,info=train_model(model,data,seed,device=hw['device'],smoke=smoke,
                                      prior=prior if dep else None)
            arrays,res=metrics(data,pred)
            commit(folder/(model+'.npz'),arrays,dict(identity(name,seed,model),split=split),
                   dict(session=run,training=info,prior_sha256=dep,evaluation=res,
                        seconds=time.monotonic()-start))
            del pred,arrays
        except OSError:
            raise
        except Exception as ex:
            if smoke:raise
            traceback.print_exc()
            errors.append(f'{name}/{seed}/{model}: {type(ex).__name__}: {ex}')
            put_json(root/'logs'/f'{run}_{name}_{seed}_{model}.error.json',dict(error=str(ex),trace=traceback.format_exc()))
            if model==OOF:
                prior=None
        finally:
            gc.collect()
            if hw['device']=='cuda':
                import torch
                torch.cuda.empty_cache()
    return errors

def write_csv(p,rows):
    if not rows:
        if p.exists():atomic(p,b'')
        return
    buf=io.StringIO(newline='')
    wr=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
    atomic(p,buf.getvalue().encode('utf8'))

def analyze(root,name,seed,n_boot,smoke,offline):
    from scoring import compare
    p=root/name/str(seed)
    rows=done(root/name/'rows.npz',dict(identity(name),smoke=smoke))
    if not rows:return None
    preds={}
    hashes={}
    y=read_arrays(root/name/'rows.npz',['y_test'])['y_test']
    for model in ORDER+('UnitGate',):
        f=p/(model+'.npz')
        r=done(f,dict(identity(name,seed,model),split=rows['split']))
        if not r:continue
        if model==OOF:
            if offline:
                q=r['info']['training']['fold_sha256']
                for i in range(5):
                    sub=done(p/'folds'/f'fold{i}.npz',dict(identity(name,seed,'prior-fold'),split=rows['split'],fold=i))
                    if not sub or sub['sha256']!=q[i]:
                        raise ValueError('Missing/different fold payload')
            orig=r['info']['training']['prior_sha256']
        if model in ('GPR-Net','UnitGate') and (OOF not in preds or r['info']['prior_sha256']!=orig):
            raise ValueError('Hybrid prior mismatch')
        hashes[model]=r['sha256']
        z=read_arrays(f)
        if offline:
            from scoring import score
            truth=read_arrays(root/name/'rows.npz',['y_cal'])['y_cal']
            retraced,_=score(truth,z['z_cal'],y,z['z_test'])
            for mode,a in retraced.items():
                if not np.allclose(a,z['p_'+mode],rtol=1e-6,atol=1e-7):
                    raise RuntimeError(f'Calibration drift: {model}/{mode}. Check environment.')
        preds[model]={mode:z['p_'+mode] for mode in ('raw','temperature','isotonic')}
    if not preds:return None
    print(f'[analysis] {name} {seed}, {len(preds)} predictors, bootstrap={n_boot}',flush=True)
    report=compare(y,preds,n_boot=n_boot,seed=9000+seed)
    report['inputs']=dict(identity(name,seed),split=rows['split'],predictions=hashes,smoke=smoke,
                          n_boot=n_boot,bootstrap_seed=9000+seed)
    path=p/('comparison.json' if n_boot==0 else f'bootstrap_{n_boot}.json')
    put_json(path,report)
    return sorted(set(ORDER)-set(preds))

def overview(root,smoke):
    scores,head,missing=[],[],{}
    current_details={}
    for dataset in NAMES:
        for s in SEEDS:
            p=root/dataset/str(s)
            models=[m for m in ORDER+('UnitGate',) if (p/(m+'.done.json')).is_file() and (p/(m+'.npz')).is_file()]
            key=f'{dataset}/{s}'
            missing[key]=[m for m in ORDER if m not in models]
            if not (p/'comparison.json').is_file():continue
            rep=get_json(p/'comparison.json')
            if set(rep['inputs']['predictions'])!=set(models):continue
            for m in models:
                rec=get_json(p/(m+'.done.json'))
                if rec['sha256']!=rep['inputs']['predictions'][m]:raise ValueError('Stale summary')
                for mode,stats in rec['info']['evaluation']['metrics'].items():
                    item=dict(dataset=dataset,seed=s,model=m,mode=mode,primary=m in PRIMARY,smoke=smoke)
                    for k in ('auc','logloss','brier','ece15','ece15_equal_mass','signed_count'):item[k]=stats[k]
                    scores.append(item)
            current_details[key]=rep['complete'] and rep['prior_present']
            for mode,x in rep['modes'].items():
                if not rep['complete']:continue
                head.append(dict(dataset=dataset,seed=s,mode=mode,smoke=smoke,total_pairs=x['n_pairs'],
                        comparable_pairs=x['comparable_matrix']['logloss']['ece15'],
                        reversed_pairs=x['reversal_matrix']['logloss']['ece15'],
                        logloss_best='|'.join(x['rankings']['logloss'][0]),ece15_best='|'.join(x['rankings']['ece15'][0])))
    write_csv(root/'scores.csv',scores)
    write_csv(root/'seven_model_rankings.csv',head)
    aggregated=[]
    for d in NAMES:
        for m in ORDER+('UnitGate',):
            for mode in ('raw','temperature','isotonic'):
                sel=[a for a in scores if (a['dataset'],a['model'],a['mode'])==(d,m,mode)]
                if len(sel)!=3:continue
                r=dict(dataset=d,model=m,mode=mode,smoke=smoke,seeds='42|102|202')
                for k in ('auc','logloss','brier','ece15','ece15_equal_mass','signed_count'):
                    a=np.asarray([v[k] for v in sel])
                    r[k+'_mean']=float(a.mean())
                    r[k+'_sample_sd']=float(a.std(ddof=1))
                aggregated.append(r)
    write_csv(root/'three_seed_summary.csv',aggregated)
    complete=not any(missing.values()) and len(head)==18 and all(current_details.values())
    put_json(root/'progress.json',dict(smoke=smoke,complete_six_groups=complete,
        missing=missing,groups_with_complete_seven_model_scores=len(head)//3,updated=now()))
    print(f'[progress] {len(head)//3}/6 groups have all seven classifiers. '
          f'All six with their priors: {complete}. Synthetic: {smoke}',flush=True)
    if smoke:print('SYNTHETIC TEST ONLY. Never use these scores in the paper.',flush=True)

def run(args):
    smoke=args.smoke
    root=args.out.resolve()/('SMOKE_ONLY' if smoke else 'BINARY_V1')
    cache=args.cache.resolve()/('tiny' if smoke else 'full')
    if args.mode=='fit' and not smoke and Path('/content').is_dir():
        drive=Path('/content/drive/MyDrive')
        if not os.path.ismount(drive.parent) or not drive.is_dir() or drive.resolve() not in root.parents:
            raise RuntimeError('Mount Google Drive and select a persistent directory in MyDrive first.')
    files={f:file_hash(BASE/f) for f in FILES}
    protocol=dict(schema=SCHEMA,smoke=smoke,files=files)
    if args.mode=='fit':
        hw=check_env(smoke)
        print('Device:',hw,flush=True)
        if not smoke:
            cache.mkdir(parents=True,exist_ok=True)
            if shutil.disk_usage(cache).free<8*1024**3:raise RuntimeError('Free at least 8 GiB on local cache disk')
        root.mkdir(parents=True,exist_ok=True)
        if (root/'protocol.json').exists():
            if get_json(root/'protocol.json')!=protocol:
                raise RuntimeError('Changed source code. Restore the saved version or start a new output directory.')
        else:
            if list(root.glob('*/rows.done.json')):raise RuntimeError('Missing protocol')
            for f in FILES:atomic(root/'source'/f,(BASE/f).read_bytes())
            put_json(root/'protocol.json',protocol)
        session=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:6]
        env=versions()
        if (root/'versions.json').exists():
            old=get_json(root/'versions.json')
            if env!=old:
                diff={n:(old.get(n),v) for n,v in env.items() if old.get(n)!=v}
                raise RuntimeError(f'Training environment changed: {diff}. Restore pinned packages or choose a fresh directory.')
        else:put_json(root/'versions.json',env)
        put_json(root/'logs'/f'{session}.json',dict(session=session,started=now(),versions=env,device=hw,
                  args=vars(args),command=sys.argv,platform=platform.platform()))
    else:
        if get_json(root/'protocol.json')!=protocol:raise RuntimeError('Use the source code snapshot matching this output.')
        if args.mode=='status':
            print(js(get_json(root/'progress.json')) if (root/'progress.json').is_file() else 'No complete group summary yet.')
            for d in args.datasets:
                for s in args.seeds:
                    p=root/d/str(s)
                    print(d,s,'models:',[m for m in ORDER+('UnitGate',) if (p/(m+'.done.json')).is_file()],
                          'folds:',len(list((p/'folds').glob('*.done.json'))))
            return
    errors=[]
    for seed in args.seeds:
        for name in args.datasets:
            try:
                if args.mode=='fit':
                    errors.extend(fit_group(root,cache,name,seed,ORDER+(('UnitGate',) if args.unit_gate else ()),hw,session,smoke))
                gc.collect()
                result=analyze(root,name,seed,0,smoke,args.mode=='report')
                if result is None: raise ValueError(f'{name} / {seed} has no predictions')
                if result:errors.append(f'{name}/{seed}: incomplete, missing {result}')
                if args.mode=='report' and args.bootstrap and not result:
                    analyze(root,name,seed,args.bootstrap,smoke,False)
                overview(root,smoke)
            except OSError:
                raise
            except Exception as e:
                if smoke:raise
                traceback.print_exc()
                errors.append(f'{name}/{seed}: {type(e).__name__} {e}')
    if errors:
        put_json(root/'last_incomplete_run.json',dict(time=now(),errors=errors))
        print('INCOMPLETE. Keep files and retry failed tasks:\n'+'\n'.join(errors),file=sys.stderr)
        return 2
    print('Requested groups finished. Output:',root,flush=True)
    return 0

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--mode',choices=['fit','report','status'],default='fit')
    ap.add_argument('--cache',type=Path,default=Path('local_cache'))
    ap.add_argument('--datasets',nargs='+',choices=NAMES,default=list(NAMES))
    ap.add_argument('--seeds',nargs='+',choices=SEEDS,type=int,default=list(SEEDS))
    ap.add_argument('--smoke',action='store_true',help='Synthetic data, CPU, tiny budgets, isolated output.')
    ap.add_argument('--unit-gate',action='store_true',help='Add a fixed unit gate as a separate ablation.')
    ap.add_argument('--bootstrap',type=int,default=0,help='Row resamples in report mode only.')
    a=ap.parse_args()
    if a.bootstrap<0 or a.bootstrap and a.mode!='report':ap.error('Use --mode report with nonnegative --bootstrap')
    if a.smoke or a.mode!='fit':os.environ['CUDA_VISIBLE_DEVICES']='-1'
    return run(a)

if __name__=='__main__':
    sys.exit(main())
