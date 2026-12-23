"""Read S scores alone and freeze choices before opening evaluation outcomes."""
from common import *
GRIDS=(20,15)
CAP=.004
LIMITS=np.arange(380,421)/1e5
FITS=("mean","42","102","202")
def choose(scores,pool,grid,c):
    ix=np.asarray(POOLS[pool],dtype="i1")
    ll=np.round(scores[:,ix,0],12)
    ok=np.round(scores[:,ix,1 if grid==15 else 2],12)<=c
    best=ll.argmin(axis=1)
    cpos=np.where(ok,ll,np.inf).argmin(axis=1)
    C=np.where(ok.any(axis=1),ix[cpos],-1)
    L=ix[best]
    assert np.array_equal(L==C,ok[np.arange(len(scores)),best])
    return np.stack([C,L],axis=-1).astype("i1")
def byfit(x):
    return dict(zip(FITS,[x.mean(axis=1),x[:,0],x[:,1],x[:,2]]))
def decide(x):
    assert x.shape==(2001,3,21,3) and np.isfinite(x).all()
    c=np.empty((4,len(POOLS),2,len(x),2),dtype="i1")
    sweep=np.empty((2,len(LIMITS),len(x),2),dtype="i1")
    fits=byfit(x)
    for i,f in enumerate(FITS):
        for j,pool in enumerate(POOLS):
            for a,grid in enumerate(GRIDS):
                c[i,j,a]=choose(fits[f],pool,grid,CAP)
    for a,grid in enumerate(GRIDS):
        for h,cap in enumerate(LIMITS):sweep[a,h]=choose(fits["mean"],"raw",grid,cap)
    assert np.array_equal(sweep[:,20],c[0,0])
    return dict(focal=c,sweep=sweep)
def commitments():
    files=["scores_S.npz","scored_S.json","prefix_S.json","prefix_V.json","maps.csv","split.json","source.json","versions.json"]
    return {n:sha(OUT/n) for n in files}
def check_frozen():
    d=js(OUT/"choice_lock.json")
    assert d["plan"]==sha(ROOT/"ACS_PROTOCOL.md")
    assert d["files"]==commitments()
    assert d["choices"]==sha(OUT/"choices.npz")
    assert d["code"]==sha(Path(__file__))
    with np.load(OUT/"scores_S.npz") as z, np.load(OUT/"choices.npz") as a:
        for k,v in decide(z["scores"]).items():assert np.array_equal(v,a[k])
    return d
def freeze():
    setup()
    lock=OUT/"choice_lock.json"
    if lock.exists():
        check_frozen()
        log("verified existing selection lock")
        return
    assert not (PR/"first_evaluation.json").exists()
    assert not (OUT/"scores_V.npz").exists()
    with np.load(OUT/"scores_S.npz") as z:decisions=decide(z["scores"])
    save_npz(OUT/"choices.npz",**decisions)
    savej(lock,dict(utc=now(),files=commitments(),plan=sha(ROOT/"ACS_PROTOCOL.md"),code=sha(Path(__file__)),
            choices=sha(OUT/"choices.npz"),focal="fit, pool, grid, sample, policy",
            sweep="grid, limit, sample, policy",policies=["C","L"],pools=list(POOLS),
            grids=GRIDS,fits=FITS,candidates=NAMES,abstain=-1,limits=LIMITS.tolist(),cap=CAP))
    check_frozen()
    log("choices frozen",sha(lock))
if __name__=="__main__":freeze()
