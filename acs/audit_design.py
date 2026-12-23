"""Reconstruct group assignments from disjoint saved identifiers; no labels are loaded."""
from common import *
def run():
    setup()
    full=js(OUT/"split.json")
    assert js(OUT/"source.json")["sha256"]==sha(ZIP)
    assert full["eligible"]==1659616 and full["total_persons"]==3214539
    union={}
    for part in ROLES:
        a=load(part,"id")
        assert np.all(np.diff(a)>0)
        assert dig(a)==ids(part)
        serial,cnt=np.unique(a//1000,return_counts=True)
        assert np.array_equal(counts(part),cnt)
        assert len(a)==full["roles"][part]["people"]
        assert len(serial)==full["roles"][part]["serials"]
        union[part]=(serial,cnt)
    allg=np.concatenate([v[0] for v in union.values()])
    size=np.concatenate([v[1] for v in union.values()])
    ix=np.argsort(allg,kind="stable")
    assert len(np.unique(allg))==len(allg)==full["serials"]
    assert size.sum()==full["eligible"]
    order=np.random.Generator(np.random.PCG64(20261222)).permutation(ix)
    cursor=0
    for role,minimum in zip(ROLES[:-1],[100000,200000,350000,350000]):
        start=cursor
        n=0
        while n<minimum:
            n+=int(size[order[cursor]])
            cursor+=1
        assert np.array_equal(np.sort(allg[order[start:cursor]]),union[role][0])
    assert np.array_equal(np.sort(allg[order[cursor:]]),union["train"][0])
    log("PASS",len(allg),"disjoint public-use serials across five pools")
    for part,rngseed in (("S",20261223),("V",20261224)):
        rng=np.random.Generator(np.random.PCG64(rngseed))
        cnt=union[part][1]
        g=len(cnt)
        starts=np.r_[0,np.cumsum(cnt)[:-1]]
        masks=np.load(PR/("prefix_"+part+".npy"),mmap_mode="r")
        expected=js(OUT/("prefix_"+part+".json"))
        assert masks.shape==(1000,int(cnt.sum())) and expected["sha256"]==dig(masks)
        for j,m in enumerate(masks):
            order=rng.permutation(g)
            lengths=np.cumsum(cnt[order])
            a=np.searchsorted(lengths,200000)
            b=np.searchsorted(lengths,250000)
            assert [int(lengths[a]),int(lengths[b])]==expected["counts"][j]
            seq=m[starts[order]]
            assert not seq[:a+1].any() and (seq[a+1:b+1]==1).all() and (seq[b+1:]==2).all()
            assert np.array_equal(m,np.repeat(m[starts],cnt))
        log("PASS",part,"all 1000 nested pairs regenerate exactly, no split serial")
    for s in SEEDS:
        perm=np.random.default_rng(s).permutation(len(union["train"][0]))
        c=union["train"][1]
        idt=load("train","id")
        seen=np.zeros(len(c),dtype="i1")
        for k,h in enumerate(np.array_split(perm,5)):
            seen[h]+=1
            rest=np.flatnonzero(~np.isin(np.arange(len(c)),h))
            ck=np.random.default_rng(s+k).permutation(rest)[:int(np.ceil(len(rest)/20))]
            isin=np.zeros(len(c),dtype="i1")
            isin[h]=1
            isin[ck]=2
            assert len(set(h).intersection(ck))==0
            sel=np.repeat(isin,c)
            pr=OUT/"training"/str(s)/("fold"+str(k)+".json")
            if pr.exists():
                meta=js(pr)
                for j,field in enumerate(["fit","hold","inner_stop"]):
                    assert dig(idt[sel==j])==meta["partition"][field]
                assert meta["seed"]==s+k
        assert (seen==1).all()
    log("PASS five cross-fitting partitions per training seed and every available training hash")
if __name__=="__main__":run()
