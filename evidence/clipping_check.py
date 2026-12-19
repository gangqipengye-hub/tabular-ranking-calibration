"""Optional post-hoc check. Change the log-loss evaluation floor only."""
from pathlib import Path
import csv,json,sys,itertools
import numpy as np
def main(root):
    out=[]
    for d in ('airlines','higgs'):
        with np.load(root/d/'rows.npz',allow_pickle=False) as z:y=z['y_test']
        for seed in (42,102,202):
            folder=root/d/str(seed)
            rep=json.loads((folder/'bootstrap_1000.json').read_bytes())
            for model in rep["primary_models"]:
                with np.load(folder/(model+'.npz'),allow_pickle=False) as z:
                    for mode in ('raw','temperature','isotonic'):
                        p=z['p_'+mode].astype('f8')
                        m=rep['modes'][mode]['metrics'][model]
                        wrong=((y==0)&(p==1))|((y==1)&(p==0))
                        for eps in [1e-15,1e-9,1e-6]:
                            q=np.clip(p,eps,1-eps)
                            ll=float(-np.where(y==1,np.log(q),np.log1p(-q)).mean())
                            if eps==1e-15:assert abs(ll-m['logloss'])<1e-12
                            out.append(dict(dataset=d,seed=seed,model=model,mode=mode,eps=eps,loss=ll,ece=m['ece15'],
                                            clipped=int((q!=p).sum()),wrong_endpoints=int(wrong.sum())))
    with (root/'clipping.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    for d in ('airlines','higgs'):
        for eps in [1e-15,1e-9,1e-6]:
            subset=[r for r in out if r['dataset']==d and r['eps']==eps]
            def pairs(m):return {(r['seed'],r['model']):r for r in subset if r['mode']==m}
            for m in ('temperature','isotonic'):
                pa,pr=pairs(m),pairs('raw')
                assert len(pa)==len(pr)==21
                up=[k for k in pa if pa[k]['ece']<pr[k]['ece'] and pa[k]['loss']>pr[k]['loss']]
                print(d,eps,m,'lowerECE+worseLL',len(up),'extra wrong endpoints',sum(pa[k]['wrong_endpoints']>0 for k in up),'total with wrong endpoints',sum(pa[k]['wrong_endpoints']>0 for k in pa),'max wrong',max(pa[k]['wrong_endpoints'] for k in pa))
if __name__=='__main__':main(Path(sys.argv[1]))
