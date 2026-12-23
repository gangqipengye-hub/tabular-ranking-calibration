"""CPU float32 training. Construct binary inputs within a batch to avoid dense tables."""
from common import *
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from networks import TabularMLP,TabularResNet,PLRResNet,GPRNet

NETS=dict(zip(MODELS[3:],(TabularMLP,TabularResNet,PLRResNet,GPRNet)))
PRED=("stop","cal","S","V")

def mats(nbin):
    scaler=StandardScaler()
    x=load("train","num")
    for i in range(0,len(x),262144):scaler.partial_fit(x[i:i+262144])
    mu=scaler.mean_.astype("f4")
    scale=np.sqrt(scaler.var_).astype("f4")+np.float32(1e-6)
    tensors={}
    for part in ("train",)+PRED:
        num=torch.from_numpy((load(part,"num")-mu)/scale)
        c=load(part,"cat")
        assert c.max()<nbin and c.min()>=-1
        idx=torch.from_numpy(np.where(c<0,nbin,c).astype("i8"))
        tensors[part]=(num,idx)
    return tensors,dict(mean=mu.tolist(),denominator=scale.tolist())

def batch_data(tensors,part,idx,nbin):
    numeric,cat=tensors[part]
    x=numeric[idx]
    # The extra column absorbs unknown categories and is never passed to the model.
    hot=torch.zeros((len(x),nbin+1),dtype=torch.float32,device="cpu")
    hot.scatter_(1,cat[idx],1.0)
    return x,hot[:,:nbin]

def make_net(name,nbin,prior):
    kwargs={}
    if name=="GPR-Net":
        z=prior["train"]
        kwargs=dict(z_mean=[[float(np.mean(z,dtype=np.float64))]],
                    z_std=[[float(np.std(z,dtype=np.float64))+1e-6]],use_gate=True)
    return NETS[name](len(NUM),nbin,1,**kwargs).cpu(),kwargs

def fit_net(s,job,path,nbin,prior):
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    np.random.seed(s)
    torch.random.default_generator.manual_seed(s)
    tensors,norm=mats(nbin)
    y={k:torch.tensor(load(k,"y"),dtype=torch.float32).view(-1,1) for k in ("train","stop")}
    epochs,batch=12,16384
    model,kwargs=make_net(job,nbin,prior)
    assert all(t.device.type=="cpu" for t in model.parameters())
    hybrid=job=="GPR-Net"
    ztree={}
    if hybrid:
        for part in ("train",)+PRED:
            ztree[part]=torch.tensor(prior[part],dtype=torch.float32).view(-1,1)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1.e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    def forward(part,idx,details=False):
        num,binary=batch_data(tensors,part,idx,nbin)
        if hybrid:return model(num,binary,ztree[part][idx],return_details=details)
        return model(num,binary)
    @torch.no_grad()
    def predict(part):
        model.eval()
        return torch.cat([forward(part,slice(i,i+batch))
                          for i in range(0,len(tensors[part][0]),batch)],dim=0)
    best=float("inf")
    state=None
    history=[]
    for e in range(1,epochs+1):
        model.train()
        total=torch.zeros(())
        perm=torch.randperm(len(y["train"]),device="cpu")
        updates=seen=0
        for idx in perm.split(batch):
            assert len(idx)>1
            opt.zero_grad(set_to_none=True)
            if hybrid:
                z,_,delta,_=forward("train",idx,True)
                penalty=.001*delta.square().mean()
            else:
                z=forward("train",idx)
                penalty=0.
            loss=F.binary_cross_entropy_with_logits(z,y["train"][idx])+penalty
            loss.backward()
            opt.step()
            total+=loss.detach()*len(idx)
            seen+=len(idx)
            updates+=1
        trainloss=total.item()/seen
        stoploss=F.binary_cross_entropy_with_logits(predict("stop"),y["stop"]).item()
        assert np.isfinite([trainloss,stoploss]).all() and seen==len(perm)
        history.append(dict(epoch=e,lr=opt.param_groups[0]["lr"],rows=seen,updates=updates,
                            train_objective=trainloss,stop_logloss=stoploss))
        sched.step()
        if stoploss<best:
            best,chosen=stoploss,e
            state={k:v.detach().clone() for k,v in model.state_dict().items()}
            torch.save(state,path/"best.pt")
        log(job,s,"epoch",e,"stop",round(stoploss,7))
    model.load_state_dict(state)
    pred={k:predict(k).numpy().ravel() for k in PRED}
    info=dict(model=job,seed=s,device="cpu",normalization=norm,best_epoch=chosen,
              best_stop_logloss=best,history=history,selection="minimum stopping log loss",
              params=dict(epochs=epochs,batch=batch,hidden=256,dropout=.1,precision="float32",
                          optimizer="AdamW",scheduler="CosineAnnealingLR",T_max=12,
                          init_lr=.002,weight_decay=1.e-4,n_num=len(NUM),n_bin=nbin,**kwargs))
    if hybrid:
        info["tau"]=F.softplus(model.tau_raw.detach()).item()
        info["params"]["lambda_res"]=.001
    return pred,info
