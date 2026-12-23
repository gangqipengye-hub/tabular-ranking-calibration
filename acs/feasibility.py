"""Post hoc accounting for the planned addition of scaled TabularResNet.

No fitting, new choices or individual rows. Partition the 1,000 paired draws by
whether the constraint is feasible under the smaller and larger candidate sets.
"""
from common import *
from decide import GRIDS,CAP,FITS,byfit,check_frozen
from summarize import RANGES,fmt,val,sem,passes

def summarize(group,base,wide,z,g,label,meta):
    row=dict(**meta,group=label,n=int(group.sum()))
    i=np.flatnonzero(group)
    paired=(label=="both")
    row["C_change"]=int((base[i,0]!=wide[i,0]).sum()) if paired else ""
    row["L_change"]=int((base[i,1]!=wide[i,1]).sum())
    for prefix,dec in [("base",base),("wide",wide)]:
        matched=label=="both" or (prefix=="wide" and label=="added")
        c,l=dec[i].T
        assert np.all(l>=0) and np.all(c>=0 if matched else c<0)
        L=z[i,l]
        Lpass=passes(L[:,g],CAP)
        results=dict(L_pass=int(Lpass.sum()),L_loss=val(L[:,0]))
        if matched:
            C=z[i,c]
            Cpass=passes(C[:,g],CAP)
            diff=C[:,0]-L[:,0]
            results.update(C_pass=int(Cpass.sum()),C_loss=val(C[:,0]),
                 gained=int((Cpass & ~Lpass).sum()),lost=int((~Cpass & Lpass).sum()),
                 delta_loss=val(diff),mcse_loss=sem(diff))
        else:
            results.update(C_pass="",C_loss="",gained="",lost="",delta_loss="",mcse_loss="")
        for k,v in results.items():row[prefix+"_"+k]=v
    return row

def run():
    check_frozen()
    assert sha(OUT/"scores_V.npz")==js(OUT/"scored_V.json")["sha256"]
    with np.load(OUT/"choices.npz") as data:locked=data["focal"]
    with np.load(OUT/"scores_V.npz") as data:evaluation=byfit(data['scores'])
    rows=[]
    for j,fit in enumerate(FITS):
        for a,b in [("raw","add_T"),("drop_T","all")]:
            assert set(POOLS[b])-set(POOLS[a])=={11} and set(POOLS[a])<set(POOLS[b])
            for k,grid in enumerate(GRIDS):
                for sn,indices in RANGES.items():
                    x,y=[locked[j,list(POOLS).index(pool),k,indices] for pool in (a,b)]
                    ok=x[:,0]>=0
                    other=y[:,0]>=0
                    assert np.all(~ok|other)
                    assert np.all(y[(~ok)&other,0]==11)
                    for d in range(2):
                        assert np.all((x[:,d]==y[:,d])|(y[:,d]==11))
                    for vn,v in RANGES.items():
                        meta=dict(fit=fit,bins=grid,S=sn,V=vn,base=a,wide=b)
                        for label,test in [("both",ok),("added",(~ok)&other),("neither",~other)]:
                            rows.append(summarize(test,x,y,evaluation[fit][v],2-k,label,meta))
    assert len(rows)==192
    csvout("feasibility.csv",rows)
    print("Feasibility partition",len(rows),"rows")
    for r in rows:
        if r["fit"]=="mean" and r["bins"]==20 and r["S"]==r["V"]==250 and r["base"]=="raw":
            print(r["group"],r["n"],"wide C passes",r["wide_C_pass"],"wide paired loss",r["wide_delta_loss"])
if __name__=="__main__":run()
