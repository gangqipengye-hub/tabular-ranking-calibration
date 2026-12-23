"""Recreate the ACS result tables from aggregated scores and the locked choices.

This program does not open microdata or per-person predictions. One full-pool
comparison is kept separate from the two nested subset sizes in each role.
"""
from common import *
from decide import GRIDS,CAP,FITS,LIMITS,byfit,check_frozen
from collections import Counter

RANGES={250:np.arange(1001,2001),200:np.arange(1,1001)}
def fmt(x):return f"{float(x):.12f}" if np.isfinite(x) else ""
def pct(a):return fmt(np.mean(a)*100) if len(a)>0 else ""
def val(a):return fmt(np.mean(a)) if len(a)>0 else ""
def sem(a,scale=1):return fmt(np.std(a,ddof=1)*scale/np.sqrt(len(a))) if len(a)>1 else ""
def name(i):return NAMES[i] if i>=0 else "none"
def col(g):return 1 if g==15 else 2
def passes(a,c):return np.round(a,12)<=c

def fixed(row,f,S,V,pair,cov):
    """Single fixed V, after a single fixed S. Compute the SE of the paired loss."""
    c,l=map(int,pair)
    g=col(row["bins"])
    row.update(C=name(c),L=name(l),feasible=int(c>=0))
    for acronym,idx in [("C",c),("L",l)]:
        for part,Z in (("S",S),("V",V)):
            row[f"{part}_{acronym}_loss"]=fmt(Z[idx,0]) if idx>=0 else ""
            row[f"{part}_{acronym}_ece"]=fmt(Z[idx,g]) if idx>=0 else ""
        row["pass_"+acronym]=int(passes(V[idx,g],CAP)) if idx>=0 else ""
    if c<0:
        row.update(delta_loss="",cluster_se="",lower="",upper="")
        return row
    weights=np.zeros((3,21))
    w=np.full(3,1/3) if f=="mean" else np.eye(3)[SEEDS.index(int(f))]
    weights[:,c]+=w
    weights[:,l]-=w
    v=weights.ravel()
    delta=V[c,0]-V[l,0]
    var=v@cov@v
    assert var>=-1.e-18
    se=np.sqrt(max(var,0.))
    margin=1.95996398454*se
    if l==c:assert delta==se==0
    row.update(delta_loss=fmt(delta),cluster_se=fmt(se),lower=fmt(delta-margin),upper=fmt(delta+margin))
    return row

def sub(row,pair,v,cap):
    c,l=pair.T
    good=c>=0
    n=int(good.sum())
    g=col(row["bins"])
    L=v[np.arange(len(l)),l]
    pass_L=passes(L[:,g],cap)
    C=v[np.flatnonzero(good),c[good]]
    pass_C=passes(C[:,g],cap)
    pass_B=pass_L[good]
    diff=pass_C.astype(int)-pass_B.astype(int)
    delta=C[:,0]-L[good,0]
    changed=c[good]!=l[good]
    assert not np.any((diff!=0)&(~changed))
    row.update(attempts=len(c),paired=n,none=len(c)-n,changed=int(changed.sum()),
               changed_model=int((c[good]%7!=l[good]%7).sum()),
               L_pass_all=int(pass_L.sum()),L_pct_all=pct(pass_L),L_loss_all=val(L[:,0]),
               C_pass=int(pass_C.sum()),L_pass=int(pass_B.sum()),C_pct=pct(pass_C),L_pct=pct(pass_B),
               gained=int((diff>0).sum()),lost=int((diff<0).sum()),
               delta_pp=pct(diff),mcse_pp=sem(diff,100),
               C_loss=val(C[:,0]),L_loss=val(L[good,0]),delta_loss=val(delta),mcse_loss=sem(delta),
               delta_on_changes=val(delta[changed]))
    return row,diff,delta

def summarize():
    check_frozen()
    sides={}
    raw=[]
    for role in ("S","V"):
        assert sha(OUT/("scores_"+role+".npz"))==js(OUT/("scored_"+role+".json"))["sha256"]
        with np.load(OUT/("scores_"+role+".npz")) as z:
            sides[role]=byfit(z["scores"])
            p=z["prior"]
            p=np.concatenate([p.mean(0,keepdims=True),p],axis=0)
            if role=="V":cov=z["cov"]
        for i,f in enumerate(FITS):
            for name_,a in zip(NAMES+["OOF-XGBoost-Ens/"+h for h in METHODS],
                               np.vstack([sides[role][f][0],p[i]]),strict=True):
                raw.append(dict(role=role,fit=f,output=name_,loss=fmt(a[0]),ECE15=fmt(a[1]),ECE20=fmt(a[2])))
    csvout("full_scores.csv",raw)
    with np.load(OUT/"choices.npz") as d:
        focal=d["focal"]
        scan=d["sweep"]
    full,paired,move,freq=[],[],[],[]
    for i,f in enumerate(FITS):
        S,V=sides["S"][f],sides["V"][f]
        for j,pool in enumerate(POOLS):
            for k,g in enumerate(GRIDS):
                root=dict(fit=f,pool=pool,bins=g)
                choices=focal[i,j,k]
                full.append(fixed(root.copy(),f,S[0],V[0],choices[0],cov))
                for sn,six in RANGES.items():
                    pairs=choices[six]
                    for (a,b),count in sorted(Counter(map(tuple,pairs)).items()):
                        freq.append(dict(**root,S=sn,C=name(a),L=name(b),count=count))
                    bysize=[]
                    for vn,vix in RANGES.items():
                        out,d,l=sub(dict(**root,S=sn,V=vn),pairs,V[vix],CAP)
                        paired.append(out)
                        bysize.append((d,l))
                    dp=bysize[1][0]-bysize[0][0]
                    dl=bysize[1][1]-bysize[0][1]
                    move.append(dict(**root,S=sn,paired=len(dp),change_pp=pct(dp),mcse_change_pp=sem(dp,100),
                                     change_loss=val(dl),mcse_change_loss=sem(dl)))
    for key,rows in (("full_choices",full),("paired",paired),("size_change",move),("choice_counts",freq)):
        csvout(key+".csv",rows)
    limits=[]
    for k,g in enumerate(GRIDS):
        for h,c in enumerate(LIMITS):
            pairs=scan[k,h]
            for sn,six in RANGES.items():
                for vn,vix in RANGES.items():
                    r,_,_=sub(dict(bins=g,cap=f"{c:.5f}",S=sn,V=vn),pairs[six],sides["V"]["mean"][vix],c)
                    limits.append(r)
    csvout("limits.csv",limits)
    for r in full:
        if r["fit"]=="mean" and r["pool"] in ("raw","add_T","all"):
            print(r["pool"],r["bins"],r["C"],r["L"],"V ECE",r["V_C_ece"],r["V_L_ece"],"dLoss",r["delta_loss"])
    print("Rows",len(raw),len(full),len(paired),len(move),len(freq),len(limits))
if __name__=="__main__":summarize()
