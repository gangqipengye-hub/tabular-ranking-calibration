"""Reconstruct the finite-pool scores. Run in two distinct phases, S then V."""
from common import *
from subsets import get_masks,DRAWS
from fit import folder,receipt,PRIOR
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct, subprocess,shutil

def library():
    ext=".dll" if os.name=="nt" else ".so"
    path=PR/("nested"+ext)
    compiler=shutil.which("g++") or shutil.which("clang++")
    if not compiler:raise RuntimeError("A C++17 compiler is required for replay from rows.")
    flags=["-std=c++17","-O3","-shared","-ffp-contract=off"]
    if os.name=="nt":flags+=["-static-libstdc++","-static-libgcc"]
    else:flags+=["-fPIC"]
    subprocess.run([compiler,*flags,str(CODE/"nested.cpp"),"-o",str(path)],check=True)
    lib=ct.CDLL(str(path))
    fn=lib.nested
    def ptr(tp):return np.ctypeslib.ndpointer(dtype=tp,flags=["C_CONTIGUOUS","ALIGNED"])
    fn.argtypes=[ct.c_int,ct.c_int,ptr("u1"),ptr("i8"),ptr("f8"),ptr("f8"),ptr("u1"),ptr("u1"),ptr("f8")]
    fn.restype=None
    return fn
def direct(y,p,mask=None):
    if mask is not None:y,p=y[mask],p[mask]
    residual=p-y
    pc=np.clip(p,1e-15,1-1e-15)
    l=-np.mean(np.where(y,np.log(pc),np.log1p(-pc)))
    def ece(k):
        b=np.searchsorted(np.linspace(0.,1.,k+1)[1:-1],p,side="right")
        return np.abs(np.bincount(b,weights=residual,minlength=k)).sum()/len(p)
    return np.array([l,ece(15),ece(20)])
def arrays(y,p):
    pc=np.clip(p,1.e-15,1.-1.e-15)
    ll=-np.where(y,np.log(pc),np.log1p(-pc))
    edge=lambda k:np.searchsorted(np.linspace(0.,1.,k+1)[1:-1],p,side="right").astype("u1")
    return ll,p-y,edge(15),edge(20)
def covariance(grouped,ct):
    # Each row of grouped is a vector of totals within one public-use serial.
    m=grouped.sum(0)/ct.sum()
    centered=grouped-ct[:,None]*m
    n,g=ct.sum(),len(ct)
    cov=(centered.T@centered)*(g/(g-1))/(float(n)**2)
    assert np.isfinite(cov).all() and np.max(np.abs(cov-cov.T))<1e-13
    return cov
def run(key):
    setup()
    assert key in ("S","V")
    if key=="S":
        assert not (OUT/"choice_lock.json").exists()
    else:
        from decide import check_frozen
        check_frozen()
        marker=PR/"first_evaluation.json"
        if not marker.exists():
            savej(marker,dict(opening_utc=now(),lock=sha(OUT/"choice_lock.json")))
        assert js(marker)["lock"]==sha(OUT/"choice_lock.json")
        log("Selection decisions verified. Now opening evaluation outcomes.")
    masks,sizes=get_masks(key)
    sizes=np.ascontiguousarray(sizes,dtype="i8")
    n=masks.shape[1]
    assert masks.shape==(DRAWS,n) and masks.min()==0 and masks.max()==2
    assert sizes.shape==(DRAWS,2)
    libs=library()
    y=load(key,"y").astype("f8")
    assert set(np.unique(y))=={0.,1.} and n==len(y)
    ct=counts(key).astype("i8")
    groupstarts=np.cumsum(ct)-ct
    scores=np.full((2*DRAWS+1,3,21,3),np.nan)
    prior=np.full((3,3,3),np.nan)
    aggregate=np.empty((len(ct),63),dtype="f8") if key=="V" else None
    with (OUT/"maps.csv").open(encoding="utf-8",newline="") as f:
        checks={(int(r["seed"]),r["model"]):r for r in csv.DictReader(f)}
    def task(t):
        k,j=t
        s,name=SEEDS[k],(MODELS+[PRIOR])[j]
        tag=checks[s,name]
        assert tag["fit"]==sha(receipt(s,name))
        with np.load(folder(s,name)/"maps.npz") as z:p=z[key]
        assert dig(p)==tag[key+"_hash"]
        assert p.shape==(3,n) and np.min(p)>=0 and np.max(p)<=1
        err=[]
        for h,vec in enumerate(p):
            if j==7:
                prior[k,h]=direct(y,vec)
                continue
            ix=j+7*h
            ll,r,b15,b20=arrays(y,vec)
            if aggregate is not None:aggregate[:,k*21+ix]=np.add.reduceat(ll,groupstarts)
            scores[0,k,ix]=direct(y,vec)
            buf=np.empty((DRAWS,2,3),dtype="f8")
            libs(DRAWS,n,masks,sizes,ll,r,b15,b20,buf)
            scores[1:DRAWS+1,k,ix]=buf[:,0]
            scores[DRAWS+1:,k,ix]=buf[:,1]
            for a in (0,499,999):
                for b in (0,1):
                    test=direct(y,vec,masks[a]<=b)
                    err.append(float(np.max(np.abs(test-buf[a,b]))))
        log(key,s,name,"direct discrepancies",max(err,default=0.))
        return max(err,default=0.)
    with ThreadPoolExecutor(min(THREADS,5)) as pool:
        maxerr=max(pool.map(task,[(s,j) for s in range(3) for j in range(8)]))
    assert maxerr<2.e-12 and np.isfinite(scores).all() and np.isfinite(prior).all()
    data=dict(scores=scores,prior=prior,n=np.r_[n,sizes.T.flatten()])
    if aggregate is not None:data["cov"]=covariance(aggregate,ct)
    save_npz(OUT/("scores_"+key+".npz"),**data)
    meta=dict(role=key,sha256=sha(OUT/("scores_"+key+".npz")),row_ids=ids(key),
              outcome_count=int(y.sum()),max_direct_error=maxerr,
              cross_checks=3*21*2*3,roles="full, 1000 nested 200k, 1000 250k",
              axes="sample, seed, candidate, metric (loss ECE15 ECE20)",seeds=SEEDS,outputs=NAMES)
    savej(OUT/("scored_"+key+".json"),meta)
    savej(PR/("scored_"+key+".json"),dict(utc=now(),metadata=sha(OUT/("scored_"+key+".json"))))
    log("complete",key,meta["sha256"])
if __name__=="__main__":run(sys.argv[1])
