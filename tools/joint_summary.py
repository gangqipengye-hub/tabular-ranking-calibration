"""Summarise paired test-only and two-sample bootstrap sensitivity. No re-training."""
from prepare_weights import *
import csv,itertools
def q(v):return dict(zip(('q025','median','q975'),np.quantile(v,[.025,.5,.975],method='inverted_cdf').tolist()))
def store(name,rows):
    with (results/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def metric(v):
    L=np.round(v[:,:,:,0],12); E=np.round(v[:,:,:,1],12)
    dl=L[:,:,i]-L[:,:,k];de=E[:,:,i]-E[:,:,k]
    R=dl*de<0
    sign=np.sign(dl)*R
    joint=R.all(axis=1)
    agree=(sign==sign[:,:1,:]).all(axis=1)&joint
    return dict(R=R,sign=sign,common=joint.sum(1),union=R.any(axis=1).sum(1),
                aligned=agree.sum(1),common_sets=joint,tied=np.any((dl==0)|(de==0),axis=(1,2)),
                efirst=E==E.min(axis=2,keepdims=True),lfirst=L==L.min(axis=2,keepdims=True))
i,k=np.triu_indices(7,1)
def summary():
    rows=[];pairs=[];movement=[];leaders=[];numeric=[]
    for d in data:
        base_inputs=base/'evidence'/'BINARY_V1'
        reports=[json.loads((base_inputs/d/str(s)/'bootstrap_1000.json').read_bytes()) for s in seeds]
        def obs(m):
            return np.array([[[[rep['modes'][m]['metrics'][a][col] for col in ['logloss','ece15']] for a in models] for rep in reports]])
        def inputs_for(which):
            return np.stack([np.stack([np.load(results/d/str(s)/(a+'_'+which+'.npy'),allow_pickle=False)
                                       for a in models],axis=1) for s in seeds],axis=1)
        jobs=inputs_for('fixed')
        arrays={name:jobs[:,:,:,j:j+2] for name,j in [('raw',0),('temperature',2),('isotonic',4)]}
        if '--fixed' not in sys.argv:
            more=inputs_for('refit')
            arrays['temperature_refit']=more[:,:,:,0:2]
            orig=inputs_for('iso_scipy')
            arrays['isotonic_refit']=orig[:,:,:,:2]
            exact=metric(more[:,:,:,2:4])
            primary=metric(orig[:,:,:,:2])
            err=np.abs(more[:,:,:,2:4]-orig[:,:,:,:2])
            assert err[:,:,:,0].max()<1.e-8
            numeric.append(dict(dataset=d,model_draws=21000,loss_max=err[:,:,:,0].max(),ece_max=err[:,:,:,1].max(),
                ece_diff_above_1e_10=int((err[:,:,:,1]>1.e-10).sum()),
                away_from_cut=int(((err[:,:,:,1]>1.e-10)&(orig[:,:,:,2]==0)).sum()),
                changed_leaders=int(np.any(exact['efirst']!=primary['efirst'],axis=2).sum()),
                changed_common=int((exact['common']!=primary['common']).sum()),
                integer_median=q(exact['common'])['median'],integer_zero=int((exact['common']==0).sum())))
        stats={}
        for name,V in arrays.items():
            mode=name.split('_')[0]
            truth=metric(obs(mode))
            r=stats[name]=metric(V)
            assert V.shape==(1000,3,7,2)
            assert not np.any(truth['tied'])
            C=truth['common_sets'][0]
            matches=((r['sign']==truth['sign']) & (truth['sign']!=0)).all(axis=1)
            intersect=(r['common_sets']&C).sum(1)
            union=(r['common_sets']|C).sum(1)
            lead=(r['efirst']&truth['efirst']).any(2)
            for t,s in enumerate(seeds):
                leaders.append(dict(dataset=d,variant=name,seed=s,leader=models[truth['efirst'][0,t].argmax()],
                     retention=int(lead[:,t].sum()),loss_retention=int((r['lfirst'][:,t]&truth['lfirst'][:,t]).any(1).sum())))
            rows.append(dict(dataset=d,variant=name,observed=int(C.sum()),**q(r['common']),
                  mean=float(r['common'].mean()),zero=int((r['common']==0).sum()),
                  exact=int((intersect==union).sum()),median_intersection=int(q(intersect)['median']),
                  jointly_directional_median=q(matches.sum(1))['median'],any_tied_draws=int(r['tied'].sum()),
                  mean_undirected_minus_aligned=float(np.mean(r['common']-r['aligned'])),
                  expected_leader_seeds=float(lead.sum(1).mean())))
            for j,(x,y) in enumerate(zip(i,k)):
                pairs.append(dict(dataset=d,variant=name,a=models[x],b=models[y],observed_common=int(C[j]),
                          common_draws=int(r['common_sets'][:,j].sum()),same_direction_as_observed=int(matches[:,j].sum())))
            if name=='raw':continue
            for ref in (['raw',mode] if name.endswith('refit') else ['raw']):
                delta=r['common']-stats[ref]['common']
                movement.append(dict(dataset=d,variant=name,reference=ref,**q(delta),
                         decreases=int((delta<0).sum()),same=int((delta==0).sum()),increases=int((delta>0).sum()),
                         changed_sets=int(np.any(r['common_sets']!=stats[ref]['common_sets'],axis=1).sum()),
                         changed_leaders=int(np.any(r['efirst']!=stats[ref]['efirst'],axis=2).sum())))
    for z in rows:print(z['dataset'],z['variant'],*[z[a] for a in ['observed','q025','median','q975','zero','exact','jointly_directional_median','any_tied_draws']])
    if '--fixed' in sys.argv:return
    store('pav_sensitivity',numeric)
    store('joint_summary',rows); store('joint_pairs',pairs);store('joint_contrasts',movement);store('joint_leaders',leaders)
if __name__=='__main__':summary()
