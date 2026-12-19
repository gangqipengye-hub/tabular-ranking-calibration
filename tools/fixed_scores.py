"""CPU-only check of aligned fits and joint holdout resampling."""
from prepare_weights import *
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct, time, subprocess
from ctypes import c_int,c_void_p
from functools import lru_cache
def compile_cpu(name):
    folder=base/'qa'
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(name+('.dll' if os.name=='nt' else '.so'))
    args=['g++','-O3','-ffp-contract=off','-std=c++17','-shared']
    args+=['-static'] if os.name=='nt' else ['-fPIC']
    subprocess.run(args+['-o',str(dest),str(base/'tools'/(name+'.cpp'))],check=True)
    return ct.CDLL(str(dest))
def weight(d,key):
    p=tmp/(d+'_'+key+'.npy')
    meta=json.loads((results/'resampling.json').read_bytes())['arrays'][d+'_'+key]
    assert digest(p)==meta['sha256']
    return np.load(p,mmap_mode='r',allow_pickle=False)
def labels(d,split):
    p=inputs()/d/'rows.npz'
    assert digest(p)==json.loads((base/'evidence/BINARY_V1'/d/'rows.done.json').read_bytes())['sha256']
    with np.load(p,allow_pickle=False) as f:return f['y_'+split].astype(np.uint8)
def get_model(d,s,model):
    orig=inputs()/d/str(s)
    q=json.loads((base/'evidence/BINARY_V1'/d/str(s)/'bootstrap_1000.json').read_bytes())
    p=orig/(model+'.npz')
    assert digest(p)==q['inputs']['predictions'][model] and not q['inputs']['smoke']
    return q,p
def run_one(job):
    d,s,m,y,w=job
    target=results/d/str(s)/(m+'_fixed.npy')
    target.parent.mkdir(parents=True,exist_ok=True)
    q,p=get_model(d,s,m)
    if target.exists():
        assert np.load(target).shape==(1000,6)
        return
    v=[]
    n=len(y)
    with np.load(p,allow_pickle=False) as f:
        for md in ['raw','temperature','isotonic']:
            pr=f['p_'+md].astype(np.float64)
            er=pr-y
            bins=np.searchsorted(np.linspace(0.,1.,16)[1:-1],pr,side='right').astype(np.uint8)
            z=np.clip(pr,1e-15,1-1e-15)
            loss=-np.where(y,np.log(z),np.log1p(-z))
            obs=q['modes'][md]['metrics'][m]
            assert abs(loss.mean()-obs['logloss'])<1e-12
            assert abs(abs(np.bincount(bins,weights=er,minlength=15)).sum()/n-obs['ece15'])<1e-12
            vals=np.empty((nboot,2),dtype=float)
            lib.fixed(nboot,n,*(a.ctypes.data for a in [w,bins,er,loss,vals]))
            assert np.isfinite(vals).all()
            v.append(vals)
    np.save(target,np.column_stack(v))
    print(d,s,m,round(time.monotonic()-t0,1),flush=True)
if __name__=='__main__':
    t0=time.monotonic()
    lib=compile_cpu('fixed')
    lib.fixed.argtypes=[c_int,c_int]+[c_void_p]*5
    lib.fixed.restype=None
    for d in data:
        w=weight(d,'test')
        y=labels(d,'test')
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(run_one,[(d,s,m,y,w) for m in models for s in seeds]))
    print('FIXED PASS')
