"""Replay the same row weights as scoring._bootstrap. Descriptive rank stability, no refits."""
from pathlib import Path
import os,sys,json,hashlib,time,itertools
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np

PRIMARY=['XGBoost','LightGBM','CatBoost','TabularMLP','TabularResNet','PLRResNet','GPR-Net']
PRED=PRIMARY+['OOF-XGBoost-Ens']
MODES=['raw','temperature','isotonic']
N=1000
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replay(root,d,s):
    start=time.monotonic()
    base=root/d/str(s)
    report=json.loads((base/'bootstrap_1000.json').read_bytes())
    assert report['inputs']['bootstrap_seed']==9000+s and report['bootstrap']['n_boot']==N
    source=root/d/'rows.npz'
    assert sha(source)==json.loads(source.with_suffix('.done.json').read_bytes())['sha256']
    with np.load(source,allow_pickle=False) as z:y=z['y_test'].astype(float)
    n=len(y)
    assert n==500000
    cols=list(itertools.product(MODES,PRED))
    ids=np.empty((len(cols),n),np.intp)
    errors=np.empty((len(cols),n),float)
    losses=np.empty_like(errors)
    edges=np.linspace(0.,1.,16)[1:-1]
    for i,(mode,m) in enumerate(cols):
        src=base/(m+'.npz')
        if mode=='raw':assert sha(src)==report['inputs']['predictions'][m]
        with np.load(src,allow_pickle=False) as z:p=z['p_'+mode].astype(float)
        ids[i]=np.searchsorted(edges,p,side='right')
        errors[i]=p-y
        pc=np.clip(p,1e-15,1-1e-15)
        losses[i]=-np.where(y==1,np.log(pc),np.log1p(-pc))
        actual=report['modes'][mode]['metrics'][m]
        assert abs(losses[i].mean()-actual['logloss'])<1e-12
        assert abs(np.abs(np.bincount(ids[i],weights=errors[i],minlength=15)).sum()/n-actual['ece15'])<1e-12
    rng=np.random.default_rng(9000+s)
    ll=np.empty((N,len(cols)))
    ec=np.empty_like(ll)
    extra={k:np.empty_like(ll) for k in ['5_equal','5_shift_first']}
    scratch=np.empty(n)
    for a in range(0,N,10):
        w=np.stack([np.bincount(rng.integers(0,n,n),minlength=n).astype(float) for _ in range(10)])
        ll[a:a+10]=(w @ losses.T)/n
        for i,(mode,m) in enumerate(cols):
            for j,weight in enumerate(w):
                np.multiply(weight,errors[i],out=scratch)
                bins=np.bincount(ids[i],weights=scratch,minlength=15)
                ec[a+j,i]=np.abs(bins).sum()/n
                if m in ('GPR-Net','TabularMLP'):
                    for k,cuts in [('5_equal',[0,3,6,9,12]),('5_shift_first',[0,2,6,9,12])]:
                        extra[k][a+j,i]=np.abs(np.add.reduceat(bins,cuts)).sum()/n
        if (a+10)%250==0:print(d,s,'replicate',a+10,round(time.monotonic()-start,1),flush=True)
    for rec in report['bootstrap']['intervals']:
        arr=ec if rec['grid']=='15_equal' else extra[rec['grid']]
        v=arr[:,cols.index((rec['mode_a'],rec['a']))]-arr[:,cols.index((rec['mode_b'],rec['b']))]
        np.testing.assert_allclose(np.quantile(v,[.025,.975]),rec['ci95'],rtol=0,atol=1e-14)
    out=dict(inputs=report['inputs'],replayed_intervals=len(report['bootstrap']['intervals']),modes={})
    assert out['replayed_intervals']==91
    for mode in MODES:
        sel=[cols.index((mode,m)) for m in PRIMARY]
        e,l=(np.round(z[:,sel],12) for z in [ec,ll])
        a,b=np.triu_indices(len(PRIMARY),1)
        pair=(e[:,a]-e[:,b])*(l[:,a]-l[:,b])
        reversals=(pair<0).sum(axis=1)
        wins=e==e.min(axis=1,keepdims=True)
        loss_wins=l==l.min(axis=1,keepdims=True)
        top=report['modes'][mode]['rankings']['ece15'][0]
        assert len(top)==1
        out['modes'][mode]=dict(ece_leader=top[0],same_ece_leader=int(wins[:,PRIMARY.index(top[0])].sum()),
            ece_leader_counts=dict(zip(PRIMARY,wins.sum(axis=0).tolist())),logloss_leader_counts=dict(zip(PRIMARY,loss_wins.sum(axis=0).tolist())),
            any_tie_draws=int((pair==0).any(axis=1).sum()),reversal_quantiles=np.quantile(reversals,[.025,.5,.975],method='inverted_cdf').tolist(),
            reversal_histogram=np.bincount(reversals,minlength=22).tolist(),
            reversal_counts_by_pair={PRIMARY[i]+' / '+PRIMARY[j]:int((pair[:,k]<0).sum()) for k,(i,j) in enumerate(zip(a,b))})
    np.savez_compressed(base/'rank_draws.npz',models=np.array(PRED),modes=np.array(MODES),logloss=ll.reshape(N,3,8),ece15=ec.reshape(N,3,8))
    (base/'rank_stability.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
    print('PASS',d,s,[(k,z['same_ece_leader'],z['reversal_quantiles']) for k,z in out['modes'].items()],flush=True)

if __name__=='__main__':
    replay(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
