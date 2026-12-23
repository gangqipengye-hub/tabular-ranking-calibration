"""Deterministic ACSIncome construction. The only initial pass over V outcomes.
The training and choice scripts never open those outcomes. Original data stay local.
"""
from common import *
import pandas as pd

def extract():
    src=js(OUT/"source.json")
    assert src["sha256"]==sha(ZIP)
    use=["SERIALNO","SPORDER","ST","PINCP","PWGTP"]+NUM+CAT
    chunks=[]
    raw=0
    with zipfile.ZipFile(ZIP) as z:
        for k in src["person_files"]:
            log("reading",k)
            with z.open(k) as handle:
                for a in pd.read_csv(handle,usecols=use,chunksize=45000,encoding="utf-8-sig",
                                     dtype={"SERIALNO":"string"},low_memory=False):
                    raw+=len(a)
                    assert a["ST"].between(1,56).all()
                    f=a.loc[(a["AGEP"]>16)&(a["PINCP"]>100)&(a["WKHP"]>0)&(a["PWGTP"]>=1)].copy()
                    serial=f["SERIALNO"]
                    assert serial.str.fullmatch(r"2018(GQ|HU)\d{7}").all()
                    # Sorted numeric representation preserves the lexicographic order of 2018 serials.
                    ident=serial.str[6:].astype("int32").to_numpy()
                    ident+=10000000*(serial.str[4:6]=="HU").to_numpy(dtype="i4")
                    sp=f["SPORDER"].to_numpy(dtype="i4")
                    assert np.all((sp>=1)&(sp<1000))
                    x=f[NUM+CAT].fillna(-1).to_numpy(dtype="f8")
                    assert np.isfinite(x).all() and np.array_equal(x,x.astype("i4"))
                    chunks.append(np.column_stack([ident,sp,f["ST"].to_numpy(dtype="i4"),x.astype("i4"),
                                  (f["PINCP"]>50000).to_numpy(dtype="i4")]))
                    if raw%450000==0:log("parsed",raw)
    a=np.concatenate(chunks)
    del chunks
    ix=np.lexsort((a[:,1],a[:,0]))
    a=a[ix]
    assert len(np.unique(a[:,2]))==51
    assert np.all((a[:-1,0]!=a[1:,0])|(a[:-1,1]<a[1:,1]))
    log("eligible rows",len(a),"of",raw)
    return a,raw

def run():
    setup()
    assert not (PR/"training_started.json").exists()
    a,raw=extract()
    serials,group,counts=np.unique(a[:,0],return_inverse=True,return_counts=True)
    n=len(serials)
    perm=np.random.default_rng(20261222).permutation(n)
    alloc=np.full(n,4,dtype="i1")
    start=0
    for j,goal in enumerate([100000,200000,350000,350000]):
        nserial=int(np.searchsorted(np.cumsum(counts[perm[start:]]),goal))+1
        sub=perm[start:start+nserial]
        assert counts[sub].sum()>=goal and counts[sub[:-1]].sum()<goal
        alloc[sub]=j
        start+=nserial
    role=alloc[group]
    assert (role==4).sum()>0
    tr=a[role==4,6:13]
    voc=[np.unique(tr[:,j]) for j in range(len(CAT))]
    savej(PR/"vocab.json",{k:v.tolist() for k,v in zip(CAT,voc)})
    info=dict(total_persons=raw,eligible=len(a),serials=n,seed=20261222,ordered=NUM,
              categorical_levels={k:len(v) for k,v in zip(CAT,voc)},roles={})
    for j,key in enumerate(ROLES):
        part=PR/key
        part.mkdir(exist_ok=True)
        b=a[role==j]
        g,c=np.unique(b[:,0],return_counts=True)
        assert np.array_equal(g,serials[alloc==j])
        assert np.array_equal(c,counts[alloc==j])
        rid=b[:,0].astype("<i8")*1000+b[:,1]
        features=np.full((len(b),len(CAT)),-1,dtype=np.int16)
        off=0
        for m,v in enumerate(voc):
            col=b[:,6+m]
            idx=np.searchsorted(v,col)
            ok=v[np.minimum(idx,len(v)-1)]==col
            features[ok,m]=idx[ok]+off
            off+=len(v)
        assert off<32767 and (key!="train" or features.min()>=0)
        xx=b[:,3:6].astype("f4")
        for name,val in (("id",rid),("num",xx),("cat",features),("counts",c.astype("i4")),
                         ("y",b[:,-1].astype("u1"))):
            np.save(part/(name+".npy"),val,allow_pickle=False)
        info["roles"][key]=dict(people=len(b),serials=len(c),ids_sha256=dig(rid),
                                 numeric_sha256=dig(xx),binary_index_sha256=dig(features))
        log(key,len(b),"people",len(c),"serials")
    assert sum(r["people"] for r in info["roles"].values())==len(a)
    assert sum(r["serials"] for r in info["roles"].values())==n
    if (OUT/"split.json").exists():assert js(OUT/"split.json")==info
    savej(OUT/"split.json",info)
    savej(PR/"prepared.json",dict(utc=now(),split=sha(OUT/"split.json"),script=sha(Path(__file__))))
    log("done",len(NUM),"+",sum(map(len,voc)),"predictors, disjoint serials")
if __name__=="__main__":run()
