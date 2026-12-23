"""Independent numerical checks after V has been evaluated.
Reconstruct maps, direct subset metrics and the fixed-comparison loss variance.
"""
from common import *
from fit import folder,PRIOR
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

def clock_check():
    times=[js(CODE/"plan_lock.json")["utc"],js(PR/"download.json")["finished"],
           js(PR/"prepared.json")["utc"],js(PR/"training_started.json")["utc"],
           js(PR/"maps.json")["utc"],js(PR/"scored_S.json")["utc"],
           js(OUT/"choice_lock.json")["utc"],js(PR/"first_evaluation.json")["opening_utc"],
           js(PR/"scored_V.json")["utc"]]
    assert all(a<b for a,b in zip(times,times[1:]))
    assert js(PR/"first_evaluation.json")["lock"]==sha(OUT/"choice_lock.json")
    assert all(times[3]<=js(f)["utc_start"]<js(f)["utc_end"]<times[4] for f in (OUT/"training").glob("*/*.json"))
    assert sha(OUT/"maps.csv")==js(PR/"maps.json")["sha256"]
    for r in "SV":
        assert js(PR/("scored_"+r+".json"))["metadata"]==sha(OUT/("scored_"+r+".json"))
    log("PASS protocol, data, fits, calibration, S scoring, choices, first V scoring order")
    return times

def direct(y,p):
    loss=log_loss(y,np.clip(p,1e-15,1-1e-15),labels=[0,1])
    metrics=[loss]
    for k in [15,20]:
        b=np.arange(k+1,dtype="f8")*(1./k)
        b[-1]=1.
        errors,_=np.histogram(p,b,weights=(y-p))
        metrics.append(np.linalg.norm(errors,ord=1)/len(p))
    return np.array(metrics)

def matrix_scores(role,probs,y,masks,archive):
    """Independent serial-level calculation, without the compiled scoring kernel.

    Factor the two nested membership matrices by serials. For each classifier,
    each column is a log-loss total or a signed residual total for one bin.
    Take absolute values only after summing serial totals for the sample.
    """
    from threadpoolctl import threadpool_limits
    assert (PR/"scored_V.json").is_file()
    assert probs.shape==(len(y),63)
    serial=counts(role).astype(np.int64)
    ends=np.r_[0,serial.cumsum()]
    assert len(y)==ends[-1]
    # One full group, then the two sets of 1,000 complete-serial subsets.
    sums=np.zeros((2001,63,36))
    n=np.zeros(2001)
    cov=np.zeros((63,63))
    avg=archive['scores'][0,:,:,0].ravel()
    edges=[np.arange(1,k,dtype=np.float64)*(1./k) for k in (15,20)]
    with threadpool_limits(limits=min(5,THREADS),user_api="blas"):
        for base in range(0,len(serial),8192):
            last=min(base+8192,len(serial))
            people=slice(ends[base],ends[last])
            starts=ends[base:last]-ends[base]
            yy=y[people].astype(np.float64)
            part=masks[:,ends[base:last]]
            member=np.empty((2001,last-base))
            member[0]=1
            member[1:1001]=(part==0)
            member[1001:]=(part!=2)
            sizes=serial[base:last]
            n+=member@sizes.astype(float)
            row=np.arange(len(yy))[:,None]
            col=36*np.arange(7)[None,:]
            whole=np.empty((len(sizes),63))
            for j in range(0,63,7):
                p=probs[people,j:j+7]
                a=np.zeros((len(yy),7*36))
                u=np.clip(p,1e-15,1.-1e-15)
                a[:,::36]=-np.log(np.where(yy[:,None]>0,u,1.-u))
                for offset,thresholds in zip([1,16],edges):
                    b=np.digitize(p,thresholds,right=False)
                    a[row,col+offset+b]=yy[:,None]-p
                grouped=np.add.reduceat(a,starts,axis=0)
                whole[:,j:j+7]=grouped[:,::36]
                sums[:,j:j+7]+=(member@grouped).reshape(2001,7,36)
            if role=='V':
                residual=whole-sizes[:,None]*avg
                cov+=residual.T@residual
    assert np.array_equal(n,archive["n"])
    calc=np.stack([sums[:,:,0],np.abs(sums[:,:,1:16]).sum(2),
                  np.abs(sums[:,:,16:]).sum(2)],axis=2)/n[:,None,None]
    calc=calc.reshape(2001,3,21,3)
    diff=float(np.abs(calc-archive['scores']).max())
    assert diff<2e-11,(role,diff)
    if role=="S":
        from decide import decide
        with np.load(OUT/"choices.npz") as recorded:
            for k,v in decide(calc).items():assert np.array_equal(recorded[k],v)
    else:
        from decide import byfit,LIMITS
        scores=byfit(archive['scores'])
        for fit,x in byfit(calc).items():
            lo=x[:,:,1:].round(12)
            hi=scores[fit][:,:,1:].round(12)
            assert np.array_equal(np.searchsorted(LIMITS,lo),np.searchsorted(LIMITS,hi))
        cov*=len(serial)/(len(serial)-1)/(len(y)**2)
        assert np.max(np.abs(cov-archive["cov"]))<2.e-16
    cnt=int(calc.size//3)
    log("PASS",role,cnt,"score triples via complete-serial matrix products, maximum error",diff)
    return dict(triples=cnt,max_absolute_difference=diff)

def audit():
    setup()
    assert (PR/"scored_V.json").is_file()
    times=clock_check()
    cal=load("cal","y").astype("f8")
    labels={r:load(r,"y") for r in "SV"}
    scores={r:np.load(OUT/("scores_"+r+".npz")) for r in "SV"}
    stored={r:scores[r]["scores"] for r in "SV"}
    masks={r:np.load(PR/("prefix_"+r+".npy"),mmap_mode="r") for r in "SV"}
    max_temp=0.
    max_map=0.
    err_max=0.
    n=0
    lossV={}
    for s0,s in enumerate(SEEDS):
        for j,m in enumerate(MODELS+[PRIOR]):
            data=folder(s,m)
            with np.load(data/"logits.npz") as logits,np.load(data/"maps.npz") as saved:
                z=logits["cal"].astype("f8")
                def g(a):return np.mean(z*(expit(a*z)-cal))
                lo,hi=np.exp([-3.,3.])
                beta=lo if g(lo)>=0 else hi if g(hi)<=0 else brentq(g,lo,hi)
                iso=IsotonicRegression(out_of_bounds="clip").fit(expit(z),cal)
                for side in "SV":
                    p0=expit(logits[side].astype("f8"))
                    pT=expit(logits[side].astype("f8")/float(saved["T"]))
                    q=np.stack([p0,pT,iso.predict(p0)])
                    max_map=max(max_map,float(np.max(np.abs(q-saved[side]))))
                    max_temp=max(max_temp,float(np.max(np.abs(expit(logits[side].astype("f8")*beta)-pT))))
                    y=labels[side]
                    for h,p in enumerate(q):
                        i=7*h+j
                        if side=="V" and m!=PRIOR:
                            pp=np.clip(p,1e-15,1.-1e-15)
                            lossV[s0,i]=np.where(y,-np.log(pp),-np.log1p(-pp))
                        a=direct(y,p)
                        e=stored[side][0,s0,i] if m!=PRIOR else scores[side]["prior"][s0,h]
                        err_max=max(err_max,float(np.max(np.abs(a-e))))
                        n+=1
                        if m==PRIOR:continue
                        for draw in (1,110,819):
                            for large in (0,1):
                                w=masks[side][draw]<=large
                                ref=stored[side][1+draw+large*1000,s0,i]
                                err_max=max(err_max,float(np.max(np.abs(direct(y[w],p[w])-ref))))
                                n+=1
            log("checked maps and subsets",s,m)
    assert max_temp<2e-6 and max_map<=1e-12 and err_max<2e-11,(max_temp,max_map,err_max)
    log("PASS",n,"independent (loss,ECE15,ECE20) triples, max abs diff",err_max)
    log("PASS map reconstruction",max_map,"inverse-temperature root check",max_temp)
    countsV=counts("V")
    starts=np.r_[0,np.cumsum(countsV)[:-1]]
    G=len(starts)
    full=list(csv.DictReader((OUT/"full_choices.csv").open(encoding="utf8")))
    examined=0
    for r in full:
        if r["C"]=="none":continue
        c,l=NAMES.index(r["C"]),NAMES.index(r["L"])
        idx=range(3) if r["fit"]=="mean" else [SEEDS.index(int(r["fit"]))]
        delta=np.mean([lossV[t,c]-lossV[t,l] for t in idx],axis=0)
        mu=delta.mean()
        total=np.add.reduceat(delta-mu,starts)
        se=np.linalg.norm(total)/len(delta)*np.sqrt(G/(G-1))
        for k,v in dict(delta_loss=mu,cluster_se=se,lower=mu-1.95996398454*se,upper=mu+1.95996398454*se).items():
            assert abs(float(r[k])-v)<2e-11,(k,v,r[k])
        examined+=1
    log("PASS direct serial-based standard errors for all",examined,"feasible fixed comparisons")
    report=dict(protocol=times[0],download_finished=times[1],prepared=times[2],
                first_training_call=times[3],maps_complete=times[4],selection_scores=times[5],
                choice_lock=times[6],open_eval=times[7],evaluation_scores=times[8],
                kind="Local UTC execution times and file digests. No external registration.",
                choice_lock_sha256=sha(OUT/"choice_lock.json"),score_triples=n,max_absolute_difference=err_max,
                scaled_max_probability_error=max_temp,reconstructed_map_max_probability_error=max_map,
                fixed_se_check_count=examined)
    if "--complete" in sys.argv:
        matrix={}
        for role in "SV":
            p=np.empty((len(labels[role]),63))
            for i,s in enumerate(SEEDS):
                for j,name in enumerate(MODELS):
                    with np.load(folder(s,name)/"maps.npz") as a:
                        p[:,i*21+j:(i+1)*21:7]=a[role].T
            matrix[role]=matrix_scores(role,p,labels[role],masks[role],scores[role])
            del p
        report["serial_matrix_replay"]=matrix
        log("PASS every locked decision, all limit checks and the V covariance matrix")
    savej(OUT/"audit.json",report)
if __name__=="__main__":audit()
