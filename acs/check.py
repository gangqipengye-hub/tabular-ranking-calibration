"""Independent verification using only public grouped scores. NumPy is sufficient."""
from pathlib import Path
import numpy as np
import json,csv,hashlib,collections,math
base=Path(__file__).resolve().parents[1]
out=base/"results/acs"
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def doc(n):return json.loads((out/n).read_text("utf8"))
def rows(n):
    with (out/(n+".csv")).open(encoding="utf8",newline="") as fp:return list(csv.DictReader(fp))
def check(x,y,eps=1.1e-11):
    global checked
    checked+=1
    if isinstance(y,str):assert x==y,(x,y)
    elif y is None:assert x=="",x
    else:assert np.isclose(float(x),y,rtol=0,atol=eps),(x,y)
def mean(x):return np.average(x) if len(x)>0 else None
def mc(x):
    if len(x)<2:return None
    return math.sqrt(float(np.sum((x-mean(x))**2))/(len(x)*(len(x)-1)))
checked=0
d=doc("choice_lock.json")
assert __debug__ and sha(base/"ACS_PROTOCOL.md")==d["plan"]
assert d["plan"]==json.loads((base/"acs/plan_lock.json").read_text("utf8"))["sha256"]
assert sha(base/"acs/decide.py")==d["code"]
assert sha(out/"choices.npz")==d["choices"]
for f,h in d["files"].items():assert sha(out/f)==h,f
assert d["grids"]==[20,15] and d["cap"]==.004 and d["policies"]==["C","L"]
assert d["fits"]==["mean","42","102","202"]
pools={"raw":range(7),"add_T":[0,1,2,3,4,5,6,11],"all":range(21),
       "drop_T":[i for i in range(21) if i!=11],"temperature":range(7,14)}
assert d["pools"]==list(pools)
assert d["candidates"][11]=="TabularResNet/temperature"
def name(x):return d["candidates"][x] if x>=0 else "none"
split=doc("split.json")
assert split["eligible"]==sum(a["people"] for a in split["roles"].values())
assert split["serials"]==sum(a["serials"] for a in split["roles"].values())
for fit in rows("maps"):
    path=out/"training"/fit["seed"]/(fit["model"].replace("OOF-XGBoost-Ens","Prior")+".json")
    assert sha(path)==fit["fit"] and json.loads(path.read_text("utf8"))["device"]=="cpu"
    assert float(fit["loss_T"])<=float(fit["loss_raw"])+1e-13
assert len(rows("maps"))==24
for item in (out/"training").glob("*/*.json"):
    meta=json.loads(item.read_text("utf8"))
    assert meta["device"]=="cpu" and meta["split"]==sha(out/"split.json")
    if "best_round" in meta:
        t=meta["stop_logloss"]
        assert np.isclose(t[meta["best_round"]-1],min(t),rtol=0,atol=1e-8)
        assert len(t)<=dict(CatBoost=1200,LightGBM=400,XGBoost=800)[meta["model"]]
    if "best_epoch" in meta:
        t=[x["stop_logloss"] for x in meta["history"]]
        assert len(t)==12 and t[meta["best_epoch"]-1]==min(t)
assert len(list((out/"training").glob("*/*.json")))==39
print("PASS protocol, CPU fits, split, calibration receipts and decision hashes")
data={}
prior={}
for r in ("S","V"):
    tag=doc("scored_"+r+".json")
    assert tag["sha256"]==sha(out/("scores_"+r+".npz"))
    assert tag["row_ids"]==split["roles"][r]["ids_sha256"]
    assert tag["outputs"]==d["candidates"] and tag["seeds"]==[42,102,202]
    cnt=np.asarray(doc("prefix_"+r+".json")["counts"])
    assert np.all(cnt[:,0]>=200000) and np.all(cnt[:,1]>=250000) and np.all(cnt[:,0]<cnt[:,1])
    with np.load(out/("scores_"+r+".npz")) as z:
        x=z["scores"]
        assert x.shape==(2001,3,21,3) and np.isfinite(x).all() and x.min()>=0
        assert np.array_equal(z["n"],np.hstack([split["roles"][r]["people"],cnt[:,0],cnt[:,1]]))
        data[r]=[np.add.reduce(x,axis=1)/3]+[x[:,k] for k in range(3)]
        y=z["prior"]
        prior[r]=[np.add.reduce(y,axis=0)/3]+list(y)
        if r=="V":cov=z["cov"]
assert cov.shape==(63,63) and np.linalg.eigvalsh(cov).min()>-1e-13
for a in rows("full_scores"):
    i=d["fits"].index(a["fit"])
    n=a["output"]
    j=a["role"]
    vv=(data[j][i][0,d["candidates"].index(n)] if n in d["candidates"] else
        prior[j][i][["raw","temperature","isotonic"].index(n.split("/")[1])])
    for key,v in zip(("loss","ECE15","ECE20"),vv):check(a[key],v)
assert len(rows("full_scores"))==192
with np.load(out/"choices.npz") as a:F=a["focal"];U=a["sweep"]
assert F.shape==(4,5,2,2001,2) and U.shape==(2,41,2001,2)
def decide(x,grid,pool,cap):
    ix=list(pools[pool])
    sub=x[:,ix,:].round(12)
    ranked=np.argsort(sub[:,:,0],axis=1,kind="stable")
    ok=np.take_along_axis(sub[:,:,grid//5-2],ranked,axis=1)<=cap
    # For 15 and 20 bins, column positions are 1 and 2.
    order=np.array(ix)[ranked]
    C=order[np.arange(len(order)),ok.argmax(1)].copy()
    C[~np.any(ok,axis=1)]=-1
    return np.column_stack((C,order[:,0]))
for i in range(4):
    for j,p in enumerate(pools):
        for k,g in enumerate((20,15)):assert np.array_equal(F[i,j,k],decide(data["S"][i],g,p,.004))
assert d["limits"]==[c/100000 for c in range(380,421)]
for k,g in enumerate((20,15)):
    for h,cap in enumerate(d["limits"]):assert np.array_equal(U[k,h],decide(data["S"][0],g,"raw",cap))
print("PASS all",F.size+U.size,"choices, including abstentions and all 41 limits")
def parse(r):
    return d["fits"].index(r["fit"]),d["pools"].index(r["pool"]),d["grids"].index(int(r["bins"]))
def win(x,g,c):return x[...,g].round(12)<=c
for row in rows("full_choices"):
    i,j,k=parse(row)
    e=2-k
    c,l=F[i,j,k,0]
    check(row["feasible"],int(c>=0))
    for key,idx in [("C",c),("L",l)]:
        check(row[key],name(idx))
        for role in ("S","V"):
            for label,col in (("loss",0),("ece",e)):
                check(row[role+"_"+key+"_"+label],data[role][i][0,idx,col] if idx>=0 else None)
        check(row["pass_"+key],int(win(data["V"][i][0,idx],e,.004)) if idx>=0 else None)
    delta=se=lo=hi=None
    if c>=0:
        z=data["V"][i][0,:,0]
        delta=z[c]-z[l]
        iset=list(range(3)) if i==0 else [i-1]
        ids=[a*21+c for a in iset]+[a*21+l for a in iset]
        block=cov[np.ix_(ids,ids)]
        m=len(iset)
        variance=block[:m,:m].mean()+block[m:,m:].mean()-2*block[:m,m:].mean()
        se=math.sqrt(max(0,variance))
        lo,hi=delta-1.95996398454*se,delta+1.95996398454*se
    for label,value in zip(("delta_loss","cluster_se","lower","upper"),(delta,se,lo,hi)):
        check(row[label],value)
assert len(rows("full_choices"))==40
print("PASS 192 full score records, 40 fixed choices and conditional loss intervals")
def start(n):return 1 if int(n)==200 else 1001
def section(n):return slice(start(n),start(n)+1000)
extras={}
def review(row,pair,x,cap,grid):
    c,l=pair.T
    ix=np.arange(1000)
    col={20:2,15:1}[grid]
    ok=c>=0
    n=int(sum(ok))
    L=x[ix,l]
    pL=win(L,col,cap)
    b=L[ok]
    a=x[ix[ok],c[ok]]
    pc=win(a,col,cap)
    pl=pL[ok]
    delta=100*pc.astype(float)-100*pl.astype(float)
    loss=a[:,0]-b[:,0]
    change=c[ok]!=l[ok]
    for key,value in dict(attempts=1000,paired=n,none=1000-n,changed=np.count_nonzero(change),
        changed_model=np.count_nonzero((c[ok]-l[ok])%7),L_pass_all=pL.sum(),L_pct_all=pL.sum()/10,
        L_loss_all=mean(L[:,0]),C_pass=pc.sum(),L_pass=pl.sum(),C_pct=mean(100*pc),L_pct=mean(100*pl),
        gained=(pc&~pl).sum(),lost=(pl&~pc).sum(),delta_pp=mean(delta),mcse_pp=mc(delta),
        C_loss=mean(a[:,0]),L_loss=mean(b[:,0]),delta_loss=mean(loss),mcse_loss=mc(loss),
        delta_on_changes=mean(loss[change])).items():check(row[key],value)
    return delta,loss
for row in rows("paired"):
    i,j,k=parse(row)
    extras[i,j,k,row["S"],row["V"]]=review(row,F[i,j,k,section(row["S"])],
                                        data["V"][i][section(row["V"])],.004,int(row["bins"]))
assert len(extras)==len(rows("paired"))==160
for r in rows("size_change"):
    i,j,k=parse(r)
    a,b=(extras[i,j,k,r["S"],n] for n in ["200","250"])
    change_pp=a[0]-b[0]
    diff=a[1]-b[1]
    check(r["paired"],len(change_pp))
    check(r["change_pp"],mean(change_pp))
    check(r["mcse_change_pp"],mc(change_pp))
    check(r["change_loss"],mean(diff))
    check(r["mcse_change_loss"],mc(diff))
assert len(rows("size_change"))==80
for r in rows("limits"):
    ix=d["limits"].index(float(r["cap"]))
    g=int(r["bins"])
    k=d["grids"].index(g)
    review(r,U[k,ix,section(r["S"])],data["V"][0][section(r["V"])],float(r["cap"]),g)
assert len(rows("limits"))==328
expected=collections.Counter()
for i in range(4):
    for j in range(5):
        for k in range(2):
            for n in (200,250):
                for c,l in F[i,j,k,section(n)]:expected[i,j,k,n,name(c),name(l)]+=1
assert sum(expected.values())==80000
recorded=rows("choice_counts")
for r in recorded:
    key=(*parse(r),int(r["S"]),r["C"],r["L"])
    check(r["count"],expected.pop(key))
assert not expected
print("PASS both coverage denominators, gains and losses, paired loss, MCSE, size contrasts and all limits")

# Post hoc accounting for the two nested candidate sets, using independent
# checks against the fixed decision arrays and the main pass/loss summaries.
seen=set()
totals=collections.defaultdict(collections.Counter)
for row in rows("feasibility"):
    i=d["fits"].index(row["fit"])
    k=d["grids"].index(int(row["bins"]))
    x,y=row["base"],row["wide"]
    assert (x,y) in (("raw","add_T"),("drop_T","all"))
    j,h=d["pools"].index(x),d["pools"].index(y)
    si,vi=section(row["S"]),section(row["V"])
    sel=F[i,j,k,si]
    expanded=F[i,h,k,si]
    groups=(sel[:,0]>=0).astype(int)+(expanded[:,0]>=0).astype(int)
    group=["neither","added","both"].index(row["group"])
    ix=np.where(groups==group)[0]
    key=(x,row["fit"],row["bins"],row["S"],row["V"])
    assert (*key,group) not in seen
    seen.add((*key,group))
    check(row["n"],len(ix))
    check(row["C_change"],np.sum(sel[ix,0]!=expanded[ix,0]) if group==2 else None)
    check(row["L_change"],np.sum(sel[ix,1]!=expanded[ix,1]))
    for prefix,choices,valid in [("base_",sel,group==2),("wide_",expanded,group>0)]:
        C,L=choices[ix].T
        assert np.all(C>=0) if valid else np.all(C<0)
        left=data["V"][i][vi][ix,L]
        u=win(left,2-k,d["cap"])
        check(row[prefix+"L_pass"],np.count_nonzero(u))
        check(row[prefix+"L_loss"],mean(left[:,0]))
        result=dict(C_pass=None,C_loss=None,gained=None,lost=None,delta_loss=None,mcse_loss=None)
        if valid:
            right=data["V"][i][vi][ix,C]
            v=win(right,2-k,d["cap"])
            diff=right[:,0]-left[:,0]
            result=dict(C_pass=v.sum(),C_loss=mean(right[:,0]),gained=np.count_nonzero(v&~u),
                lost=np.count_nonzero(u&~v),delta_loss=mean(diff),mcse_loss=mc(diff))
        for name,value in result.items():check(row[prefix+name],value)
        z=totals[(x if prefix=="base_" else y,*key[1:])]
        z["attempts"]+=len(ix)
        z["L_pass_all"]+=int(u.sum())
        if valid:
            z["paired"]+=len(ix)
            z["C_pass"]+=int(v.sum())
            z["loss"]+=float(sum(diff))
assert len(seen)==192 and len(totals)==128
for r in rows("paired"):
    if r["pool"]=="temperature":continue
    t=totals[(r["pool"],r["fit"],r["bins"],r["S"],r["V"])]
    for field in ("attempts","L_pass_all","paired","C_pass"):check(r[field],t[field])
    check(r["delta_loss"],t["loss"]/t["paired"] if t["paired"] else None)
print("PASS 192 post hoc feasibility rows and 128 matched summaries")
print("PASS",checked,"scalar fields and",F.size+U.size,"subset and full decision entries")
