"""Create the paired nonparametric test and calibration resampling weights, on CPU."""
from pathlib import Path
import os, hashlib, json, sys
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
base=Path(__file__).resolve().parents[1]
results=base/'results'
tmp=base/'qa'/'weights'
data=['airlines','higgs']
models=['XGBoost','LightGBM','CatBoost','TabularMLP','TabularResNet','PLRResNet','GPR-Net']
seeds=[42,102,202]
nboot=1000
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inputs():
    return Path(sys.argv[1]) if len(sys.argv)>1 else base.parents[1]/'A100_20261219/session_041948/CPU_REPORT/BINARY_V1'
def prepare():
    tmp.mkdir(exist_ok=True,parents=True)
    results.mkdir(exist_ok=True,parents=True)
    info={'numpy':np.__version__,'rng':'NumPy default_rng PCG64, integers dtype int64, one call per resample','n':nboot,'arrays':{}}
    for i,d in enumerate(data):
        for split,n,seed in [('test',500000,26011+i),('cal',250000,26021+i)]:
            key=d+'_'+split
            f=tmp/(key+'.npy')
            rng=np.random.default_rng(seed)
            arr=np.lib.format.open_memmap(f,mode='w+',dtype=np.uint8,shape=(nboot,n))
            maxw=0
            for j in range(nboot):
                w=np.bincount(rng.integers(0,n,n),minlength=n)
                assert w.max()<256 and w.sum()==n
                maxw=max(maxw,int(w.max()))
                arr[j]=w
            arr.flush()
            del arr
            info['arrays'][key]=dict(seed=seed,rows=n,max_weight=maxw,sha256=digest(f))
            print(key,info['arrays'][key],flush=True)
    (results/'resampling.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':prepare()
