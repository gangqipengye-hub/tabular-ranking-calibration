"""Targeted CPU audit of the 322 recorded disagreements above 1e-10.
No model training. Re-evaluates only isotonic calibration on saved logits.
Requires row_outputs.zip plus the results/ directory. Original experiment files are read-only.
Run python -B tools/check_edges.py [path/to/row_outputs.zip].
"""
import os,sys,io,csv,json,hashlib
from pathlib import Path
from zipfile import ZipFile
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
root=Path(__file__).resolve().parents[1]
archive=Path(sys.argv[1]) if len(sys.argv)>1 else root/'row_outputs.zip'
out=root/'results/selection'
out.mkdir(exist_ok=True,parents=True)
R=root/'results'
models='XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net'.split()
seeds=[42,102,202]
meta=json.loads((R/'resampling.json').read_bytes())
edges=np.linspace(0.,1.,16)[1:-1]
def gen(key,wanted):
    ref=meta['arrays'][key]
    rng=np.random.default_rng(ref['seed'])
    n=ref['rows']
    z={}
    for b in range(max(wanted)+1):
        samples=rng.integers(0,n,n)
        if b in wanted:z[b]=np.bincount(samples,minlength=n).astype(np.uint8)
    return z
def load(arc,name):
    data=arc.read('original_npz/'+name+'.npz')
    assert hashlib.sha256(data).hexdigest()==checks['original_npz/'+name+'.npz']
    return np.load(io.BytesIO(data),allow_pickle=False)
def grid(d,kind,col):
    return np.array([[np.load(R/d/str(s)/(m+kind+'.npy'),allow_pickle=False)[:,col] for m in models] for s in seeds])
allrows=[]
with ZipFile(archive) as z:
    checks={p:h for h,p in (x.split('  ',1) for x in z.read('SHA256SUMS.txt').decode().splitlines())}
    for d in ['airlines','higgs']:
        base=grid(d,'_iso_scipy',1);integer=grid(d,'_refit',3)
        flagged=np.abs(base-integer)>1e-10
        leader=base.round(12).argmin(1)!=integer.round(12).argmin(1)
        wanted=set(np.argwhere(flagged)[:,2])
        print(d,len(wanted),'draws,',flagged.sum(),'scores,',leader.sum(),'different leaders',flush=True)
        wc=gen(d+'_cal',wanted);wt=gen(d+'_test',wanted)
        with load(z,d+'/rows') as arrays:yc=arrays['y_cal'].astype(float);yt=arrays['y_test'].astype(float)
        for si,s in enumerate(seeds):
            for mi,m in enumerate(models):
                B=np.flatnonzero(flagged[si,mi,:])
                if len(B)==0:continue
                with load(z,f'{d}/{s}/{m}') as arrays:
                    pc=expit(arrays['z_cal'].astype(float));pt=expit(arrays['z_test'].astype(float))
                for b in B:
                    iso=IsotonicRegression(increasing=True,out_of_bounds='clip').fit(np.repeat(pc,wc[b]),np.repeat(yc,wc[b]))
                    p=np.clip(iso.predict(pt),0.,1.)
                    errors=np.bincount(np.searchsorted(edges,p,side='right'),weights=(p-yt)*wt[b],minlength=15)
                    ece=np.abs(errors).sum()/len(yt)
                    a=base[si,mi,b];c=integer[si,mi,b]
                    allrows.append(dict(dataset=d,seed=s,model=m,draw_zero_based=b,reference=ece,main=a,alternative=c,
                        abs_error_main=abs(ece-a),abs_error_alternative=abs(ece-c),leader_differs=int(leader[si,b])))
        del wt,wc
assert len(allrows)==322 and max(r['abs_error_main'] for r in allrows)<1e-10
with (out/'edge_checks.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
print('rows',len(allrows),'max primary error',max(r['abs_error_main'] for r in allrows),
      'primary errors > 1e-10',sum(r['abs_error_main']>1e-10 for r in allrows))
