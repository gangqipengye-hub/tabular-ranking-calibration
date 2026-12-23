"""Train one job at a time. No calibration, selection or evaluation outcomes here."""
from common import *
import importlib.metadata as meta
import math,subprocess
from scipy.sparse import csr_matrix

PRED=("stop","cal","S","V")
FOLDS=["fold"+str(k) for k in range(5)]
PRIOR="Prior"
def width():return sum(js(OUT/"split.json")["categorical_levels"].values())
def folder(s,job):return PR/"fits"/str(s)/job
def receipt(s,job):return OUT/"training"/str(s)/(job+".json")
def good(s,job):
    fn=receipt(s,job)
    if not fn.is_file():return False
    q=js(fn)
    assert q["split"]==sha(OUT/"split.json") and q["device"]=="cpu"
    path=folder(s,job)/"logits.npz"
    if not path.exists():return False
    with np.load(path) as a:
        assert {k:dig(a[k]) for k in a.files}==q["arrays"]
    return True
def sparse(part):
    x=load(part,"num")
    c=load(part,"cat")
    n=len(x)
    a,b=x.shape[1],c.shape[1]
    col=np.empty((n,a+b),dtype="i4")
    col[:,:a]=np.arange(a)
    col[:,a:]=np.where(c>=0,c+a,-1)
    vals=np.ones((n,a+b),dtype="f4")
    vals[:,:a]=x
    if col.min()>=0:
        idx=np.arange(0,(a+b)*n+1,a+b,dtype="i4")
        vals=vals.reshape(-1)
        col=col.reshape(-1)
    else:
        keep=col>=0
        idx=np.empty(n+1,dtype="i4")
        idx[0]=0
        idx[1:]=np.cumsum(keep.sum(1))
        vals=vals[keep]
        col=col[keep]
    mat=csr_matrix((vals,col,idx),shape=(n,a+width()))
    assert mat.has_sorted_indices and mat.has_canonical_format
    return mat
def parts(s,k):
    ct=counts("train")
    n=len(ct)
    ix=np.arange(n)
    perm=np.random.default_rng(s).permutation(n)
    h=np.array_split(perm,5)[k]
    other=np.setdiff1d(ix,h,assume_unique=True)
    check=np.random.default_rng(s+k).permutation(other)[:math.ceil(len(other)*.05)]
    mask=np.zeros(n,dtype="i1")
    mask[h]=1
    mask[check]=2
    rows=np.repeat(mask,ct)
    return tuple(np.flatnonzero(rows==j) for j in [0,1,2])
def gen_prior(s):
    assert all(good(s,k) for k in FOLDS)
    n=len(load("train","id"))
    train=np.full(n,np.nan,dtype="f8")
    by={key:[] for key in PRED}
    for k,f in enumerate(FOLDS):
        with np.load(folder(s,f)/"logits.npz") as a:
            hold=parts(s,k)[1]
            assert np.isnan(train[hold]).all()
            train[hold]=a["hold"]
            for v in by:by[v].append(a[v])
    assert np.isfinite(train).all()
    vals={"train":train}
    for v in by:vals[v]=np.mean(np.stack(by[v]),axis=0,dtype="f8")
    return vals,dict(device="cpu",model=PRIOR,seed=s,selection="Five held-out margins on training and the arithmetic mean on each other role.")
def run_tree(s,job,p):
    import trees
    x=sparse("train")
    y=load("train","y")
    features={k:sparse(k) for k in PRED}
    if job in MODELS[:3]:
        return trees.fit(job,(x,y),(features["stop"],load("stop","y")),features,s,p)
    k=FOLDS.index(job)
    inside,hold,check=parts(s,k)
    features["hold"]=x[hold]
    logits,info=trees.fit("XGBoost",(x[inside],y[inside]),(x[check],y[check]),features,s+k,p)
    info.update(base_seed=int(s),fold=int(k),n_hold=len(hold),
                partition={name:dig(load("train","id")[pos]) for name,pos in
                           zip(("fit","hold","inner_stop"),(inside,hold,check))})
    return logits,info
def run_one(s,job):
    setup()
    assert s in SEEDS and job in MODELS+FOLDS+[PRIOR]
    if good(s,job):return
    first=PR/"training_started.json"
    if not first.is_file():savej(first,dict(utc=now(),split=sha(OUT/"split.json")))
    assert js(PR/"prepared.json")["split"]==js(first)["split"]==sha(OUT/"split.json")
    p=folder(s,job)
    p.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    utc=now()
    log("start",s,job,THREADS,"CPU threads")
    scripts=["fit.py","common.py"]
    if job==PRIOR:vals,info=gen_prior(s)
    elif job in FOLDS or job in MODELS[:3]:
        vals,info=run_tree(s,job,p)
        scripts+=["trees.py"]
    else:
        from neural import fit_net
        prior=None
        if job=="GPR-Net":
            assert good(s,PRIOR)
            prior=np.load(folder(s,PRIOR)/"logits.npz")
        vals,info=fit_net(s,job,p,width(),prior)
        scripts+=["networks.py","neural.py"]
    assert info["device"]=="cpu"
    for k,v in vals.items():
        assert v.ndim==1 and np.isfinite(v).all()
        assert len(v)==(info["n_hold"] if k=="hold" else len(load(k,"id")))
    save_npz(p/"logits.npz",**vals)
    info.update(utc_start=utc,utc_end=now(),seconds=time.perf_counter()-start,
                split=sha(OUT/"split.json"),threads=THREADS,
                recipe_sha256={k:sha(CODE/k) for k in scripts},
                arrays={k:dig(v) for k,v in vals.items()},
                files={f.name:sha(f) for f in p.iterdir() if f.is_file()})
    savej(receipt(s,job),info)
    assert good(s,job)
    log("saved",s,job,"best",info.get("best_round",info.get("best_epoch")),"seconds",round(info["seconds"],1))
def launch(scope):
    setup()
    versions={m:meta.version(m) for m in ["numpy","scipy","pandas","scikit-learn","torch","catboost","xgboost","lightgbm","requests"]}
    versions["python"]=sys.version.split()[0]
    if (OUT/"versions.json").is_file():
        if js(OUT/"versions.json")!=versions:log("Package versions differ from the recorded run.")
    savej(OUT/"versions.json",versions)
    todo=[]
    for s in SEEDS:
        if scope in ("all","trees"):todo+=[(s,k) for k in MODELS[:3]+FOLDS+[PRIOR]]
        if scope in ("all","networks"):todo+=[(s,k) for k in MODELS[3:]]
    assert todo
    for i,(s,job) in enumerate(todo,1):
        if good(s,job):
            log(i,len(todo),s,job,"verified on disk")
            continue
        log(i,len(todo),s,job)
        subprocess.run([sys.executable,"-B","-u",str(Path(__file__).resolve()),"one",str(s),job],check=True)
    log("completed",len(todo),scope)
if __name__=="__main__":
    if sys.argv[1:2]==["one"]:run_one(int(sys.argv[2]),sys.argv[3])
    else:launch(sys.argv[1] if len(sys.argv)>1 else "all")
