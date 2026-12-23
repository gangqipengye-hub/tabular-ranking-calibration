"""Verify recorded artifacts, grouped priors and sampled logits from saved weights.
Use only on original, trusted local model files from this run. No outcomes are read.
"""
from common import *
from fit import folder,receipt,parts,good,PRIOR,FOLDS,PRED,width
from contextlib import chdir
from scipy.sparse import csr_matrix
import argparse

def samples(n):
    return np.unique(np.r_[0,n-1,np.random.default_rng(201812).choice(n,min(n,1024),replace=False)])
def design(part,idx):
    num=load(part,"num")[idx]
    cats=load(part,"cat")[idx]
    x=np.zeros((len(idx),width()),dtype="float32")
    rows,cols=np.nonzero(cats>=0)
    x[rows,cats[rows,cols]]=1.
    return num,x
def verify_metadata(seed,job):
    assert good(seed,job)
    p=folder(seed,job)
    info=js(receipt(seed,job))
    for f,h in info["files"].items():assert sha(p/f)==h,(p.name,f)
    for f,h in info["recipe_sha256"].items():
        if job=="XGBoost" and seed==42 and f=="trees.py" and h==sha(CODE/"trees_first.py"):continue
        assert sha(CODE/f)==h,(job,f)
    return p,info
def verify_tree(seed,job):
    p,info=verify_metadata(seed,job)
    n=info["best_round"]
    if job in FOLDS or job=="XGBoost":
        import xgboost as xgb
        model=xgb.Booster(params={"nthread":2,"device":"cpu"})
        model.load_model(bytearray((p/"tree.ubj").read_bytes()))
        model.set_param({"nthread":2,"device":"cpu"})
        def pred(a):
            return model.predict(xgb.DMatrix(a,nthread=2),iteration_range=(0,n),output_margin=True)
    elif job=="CatBoost":
        import catboost as cb
        model=cb.CatBoostClassifier()
        with chdir(p):model.load_model("tree.cbm")
        def pred(a):
            return model.predict(a,prediction_type="RawFormulaVal",ntree_end=n,thread_count=2)
    else:
        import lightgbm as lgb
        model=lgb.Booster(model_str=(p/"tree.txt").read_text(encoding="utf-8"))
        def pred(a):
            return model.predict(a,raw_score=True,num_iteration=n,num_threads=2)
    total=0
    err=0.
    with np.load(p/"logits.npz") as z:
        for key in z.files:
            truth=z[key]
            pick=samples(len(truth))
            if key=="hold":
                idx=parts(seed,FOLDS.index(job))[1][pick]
                x,u=design("train",idx)
            else:
                x,u=design(key,pick)
            assert np.min(x)>0
            replay=pred(csr_matrix(np.column_stack((x,u))))
            err=max(err,float(np.max(np.abs(replay-truth[pick]))))
            total+=len(pick)
    assert err<1.e-8,(seed,job,err)
    log("verified",seed,job,total,"sample logits",err)
    return total,err
def verify_prior(seed):
    p,_=verify_metadata(seed,PRIOR)
    data={f:np.load(folder(seed,f)/"logits.npz") for f in FOLDS}
    with np.load(p/"logits.npz") as z:
        for key in PRED:
            expected=np.sum([data[f][key].astype("f8") for f in FOLDS],axis=0)/5
            assert np.array_equal(z[key],expected)
        idx=[]
        zt=z["train"]
        for j,f in enumerate(FOLDS):
            hold=parts(seed,j)[1]
            assert np.array_equal(zt[hold],data[f]["hold"])
            idx.append(hold)
        assert np.array_equal(np.sort(np.hstack(idx)),np.arange(len(zt)))
    for x in data.values():x.close()
    log("verified all out-of-fold and fold-average margins",seed)
def verify_net(seed,job):
    import torch,networks
    p,info=verify_metadata(seed,job)
    packed=torch.load(p/"best.pt",map_location="cpu",weights_only=True)
    hybrid=job=="GPR-Net"
    kwargs={}
    if hybrid:
        kwargs={"z_mean":[[0.]],"z_std":[[1.]]}
        prior=np.load(folder(seed,PRIOR)/"logits.npz")
    net=getattr(networks,job.replace("-",""))(3,width(),1,**kwargs).cpu()
    net.load_state_dict(packed)
    net.eval()
    stat=info["normalization"]
    mean=np.array(stat["mean"],dtype="f4")
    scale=np.array(stat["denominator"],dtype="f4")
    xt=load("train","num")
    assert np.array_equal(mean,xt.mean(0,dtype="f8").astype("f4"))
    assert np.allclose(scale,xt.std(0,dtype="f8")+1e-6,rtol=2e-7)
    total=0
    err=0.
    with torch.no_grad(),np.load(p/"logits.npz") as z:
        for key in PRED:
            truth=z[key]
            idx=samples(len(truth))
            x,u=design(key,idx)
            args=[torch.from_numpy((x-mean)/scale),torch.from_numpy(u)]
            if hybrid:args.append(torch.from_numpy(prior[key][idx].astype("f4")[:,None]))
            replay=net(*args).flatten().numpy()
            err=max(err,float(np.max(np.abs(replay-truth[idx]))))
            total+=len(idx)
    if hybrid:prior.close()
    assert err<=2.e-5,(seed,job,err)
    log("verified",seed,job,total,"sample logits",err)
    return total,err
if __name__=="__main__":
    setup()
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--trees",action="store_true")
    args=parser.parse_args()
    errs=[]
    nets=[]
    if not args.trees:
        import torch
        torch.set_num_threads(2)
    for s in (SEEDS if args.seed is None else [args.seed]):
        for model in MODELS[:3]+FOLDS:errs.append(verify_tree(s,model))
        verify_prior(s)
        if not args.trees:
            for model in MODELS[3:]:nets.append(verify_net(s,model))
    for label,z in (("tree",errs),("network",nets)):
        if z:log("PASS",label,len(z),"fits",sum(n for n,_ in z),"predictions. Max difference",max(v for _,v in z))
