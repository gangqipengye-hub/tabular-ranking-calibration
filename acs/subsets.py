"""Make nested subset masks with complete serials, independently on S and V."""
from common import *

DRAWS=1000
GOALS=(200000,250000)
def place(key):return PR/("prefix_"+key+".npy")
def get_masks(key):
    path=place(key)
    expected=OUT/("prefix_"+key+".json")
    if not path.exists():make(key)
    a=np.load(path,mmap_mode="r")
    design=js(expected)
    assert design['sha256']==dig(a)
    return a,np.asarray(design['counts'])
def make(key):
    seed={"S":20261223,"V":20261224}[key]
    g=counts(key).astype("i8")
    m,n=len(g),int(g.sum())
    rng=np.random.default_rng(seed)
    sizes=np.empty((DRAWS,2),dtype="i8")
    grp=np.empty(m,dtype="u1")
    path=place(key)
    mask=np.lib.format.open_memmap(path,mode="w+",dtype="u1",shape=(DRAWS,n))
    # Category 0 is the 200k prefix. Category 1 extends it to 250k.
    # Category 2 is outside both. The mask preserves the original row order.
    for j in range(DRAWS):
        perm=rng.permutation(m)
        cs=np.cumsum(g[perm])
        a,b=np.searchsorted(cs,GOALS)
        assert 0<a<b<m
        sizes[j]=cs[[a,b]]
        assert cs[a-1]<GOALS[0]<=cs[a] and cs[b-1]<GOALS[1]<=cs[b]
        grp.fill(2)
        grp[perm[:a+1]]=0
        grp[perm[a+1:b+1]]=1
        mask[j]=np.repeat(grp,g)
        if (j+1)%250==0:log(key,j+1)
    mask.flush()
    check=dict(role=key,ids=ids(key),seed=seed,draws=DRAWS,
               order="200k then 250k targets, complete serials",sha256=dig(mask),
               counts=sizes.tolist(),minimum=sizes.min(0).tolist(),maximum=sizes.max(0).tolist())
    out=OUT/("prefix_"+key+".json")
    if out.exists():assert js(out)==check
    savej(out,check)
    log("done",key,check["minimum"],check["maximum"],check["sha256"])
if __name__=="__main__":
    setup()
    make("S")
    make("V")
