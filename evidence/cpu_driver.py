"""Recalculate in a private CPU-only working copy. Original training outputs stay intact."""
from pathlib import Path
import hashlib,os,sys,json,zipfile,subprocess,time,platform
from importlib.metadata import version
BASE=Path(__file__).resolve().parent
OUT=BASE/'BINARY_V1'
REF=BASE.parent/'Review_summary.zip'
os.environ.update(CUDA_VISIBLE_DEVICES='-1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
sys.path.insert(0,str(OUT/'source'))
def sha(p):
    with p.open('rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()

def init():
    assert sha(REF)=='f2961f215118dbe15f38b209bb7ab898efeb5be0410f23e5c45d4ca46a7f28fe'
    OUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(REF) as z:
        for name in z.namelist():
            dst=OUT/name
            assert OUT in dst.resolve().parents
            dst.parent.mkdir(exist_ok=True,parents=True)
            raw=z.read(name)
            if dst.is_file():assert dst.read_bytes()==raw
            else:dst.write_bytes(raw)
    spec=json.loads((OUT/'protocol.json').read_text())
    assert not spec['smoke']
    for f,h in spec['files'].items():assert sha(OUT/'source'/f)==h
    env={'python':platform.python_version(),'platform':platform.system(),'mode':'CPU','resamples':1000,
         'packages':{p:version(p) for p in ['numpy','scipy','scikit-learn']},'source':spec}
    (BASE/'cpu_versions.json').write_text(json.dumps(env,indent=2)+'\n')
    print(env,flush=True)

def go(d,s):
    import run as r,numpy as np
    p=OUT/d/str(s)
    rows=r.done(OUT/d/'rows.npz',dict(r.identity(d),smoke=False))
    assert rows
    with np.load(OUT/d/'rows.npz',allow_pickle=False) as a:
        for split in ('train','stop','cal','test'):
            chk=rows['info']['shape_and_hashes'][split]
            assert r.arr_hash(a['id_'+split])==chk['ids_sha256'] and r.arr_hash(a['y_'+split])==chk['y_sha256']
        assert np.array_equal(np.sort(np.concatenate([a['id_'+k] for k in ('train','stop','cal','test')])),np.arange(10_000_000 if d=='airlines' else 11_000_000))
    start=time.monotonic()
    print('Verified row indices and labels',d,s,flush=True)
    if not (p/'bootstrap_1000.json').is_file():
        missing=r.analyze(OUT,d,s,1000,False,True)
        assert missing==[]
    new=r.get_json(p/'bootstrap_1000.json')
    old=r.get_json(p/'comparison.json')
    assert new['inputs']==dict(old['inputs'],n_boot=1000)
    require=new['bootstrap']
    assert require['n_boot']==1000 and require['seed']==9000+s and require['status']=='computed' and len(require['intervals'])==91
    for m in ('raw','temperature','isotonic'):
        a,b=old['modes'][m],new['modes'][m]
        assert a['rankings']==b['rankings'] and a['reversal_matrix']==b['reversal_matrix']
        for name in a['metrics']:
            for metric in ('auc','logloss','brier','ece15','ece15_equal_mass','ece15_equal_mass_keep_ties'):
                assert abs(a['metrics'][name][metric]-b['metrics'][name][metric])<1e-12,(d,s,name,m,metric)
    print('VERIFIED',d,s,'1000 resamples, 91 CIs',round(time.monotonic()-start,2),flush=True)

def main():
    init()
    inv=json.loads((BASE.parent/'drive_checksums.json').read_text())
    waiting=[(d,s) for s in (42,102,202) for d in ('airlines','higgs')]
    active={}
    fail=[]
    t=time.monotonic()
    while waiting or active:
        for key,proc in list(active.items()):
            if proc.poll() is not None:
                if proc.returncode: fail.append(key)
                print('FINISH',key,proc.returncode,flush=True)
                del active[key]
        for d,s in waiting.copy():
            if len(active)>=2:break
            check=[(OUT/p,n) for p,n,*_ in inv if p.startswith(f'{d}/{s}/') or p==d+'/rows.npz']
            if len(check)!=14 or not all(f.exists() and f.stat().st_size==n for f,n in check): continue
            print('START',d,s,flush=True)
            with (BASE/f'{d}_{s}.log').open('a',encoding='utf8') as log:
                active[d,s]=subprocess.Popen([sys.executable,'-B','-u',__file__,d,str(s)],stdout=log,stderr=subprocess.STDOUT)
            waiting.remove((d,s))
        if time.monotonic()-t>5400 and waiting:raise TimeoutError(waiting)
        if waiting or active:time.sleep(4)
    if fail:raise RuntimeError(fail)
    print('PASS 6/6',flush=True)
if __name__=='__main__':
    if len(sys.argv)==3:go(sys.argv[1],int(sys.argv[2]))
    else:main()
