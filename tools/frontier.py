"""Recheck observed and resampled frontiers and the calibration comparison.
Run python -B tools/frontier.py from the analysis root. Requires NumPy.
The archived scores stay paired by task, seed and test draw. No fitting.
"""
from pathlib import Path
from itertools import combinations
import hashlib, csv
import numpy as np

base = Path(__file__).resolve().parents[1]
out = base/'results/frontier'
out.mkdir(exist_ok=True,parents=True)
models = 'XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net'.split()
seeds = (42,102,202)
modes = ('raw','temperature','isotonic')
source = base/'evidence/BINARY_V1/scores.csv'
with source.open(encoding='utf8') as f:
    obs = {(r['dataset'],int(r['seed']),r['mode'],r['model']):(float(r['logloss']),float(r['ece15']))
           for r in csv.DictReader(f) if r['primary']=='True'}
assert len(obs)==126
inputs = [source]
def read(task,tag):
    arrays=[]
    for s in seeds:
        group=[]
        for m in models:
            p=base/f'results/{task}/{s}/{m}_{tag}.npy'
            inputs.append(p)
            v=np.load(p,allow_pickle=False)
            assert len(v)==1000 and np.isfinite(v).all()
            group.append(v)
        arrays.append(np.stack(group,axis=1))
    return np.round(np.stack(arrays),12)
def save(stem,rows):
    with (out/(stem+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def frontier(l,e):
    # Count strict records in ECE after sorting on log loss.
    order=l.argsort(axis=-1)
    ordered=np.take_along_axis(e,order,axis=-1)
    record=ordered==np.minimum.accumulate(ordered,axis=-1)
    for x in (l,e):assert np.all(np.diff(np.sort(x,axis=-1),axis=-1)>0)
    f=np.take_along_axis(record,order.argsort(axis=-1),axis=-1)
    for j in range(l.shape[-1]):
        strict=((l<l[...,j,None])&(e<e[...,j,None])).any(-1)
        assert np.array_equal(f[...,j],~strict)
    return f
def n(v):return int(v.sum())
def subset_summary(label,den,L,E,target):
    # Within each draw, consider competitors beating the target on both metrics
    # at the SAME seed. Report the biggest qualifying ECE advantage in that draw.
    mask=(L<L[:,:,target,None])&(E<E[:,:,target,None])
    which=mask.any(2)
    maxgap=np.where(mask,E[:,:,target,None]-E,0.).max((0,2))
    count=which.sum(0)
    hit=den & (count>0)
    assert np.array_equal(maxgap>0,which.any(0))
    g=maxgap[hit]
    return dict(contrast=label,eligible=n(den),any_hit=n(hit),
        **{f'hit_seed_{s}':n(den&which[i]) for i,s in enumerate(seeds)},
        **{f'exactly_{k}_seeds':n(den&(count==k)) for k in range(len(seeds)+1)},
        median_max_gap=float(np.median(g)),**{f'gt_{h}_millionths':n(g>h/1e6) for h in (100,500,1000)}),maxgap,which,np.round(np.where(mask,E[:,:,target,None]-E,0.).max(-1),12)
fixed=[]; strengths=[]; removals=[]; changes=[]; scenarios=[]; controls=[]; evidence=[]
pipelines=[]; joint_check=[]; margins=[]
for task in ('airlines','higgs'):
    a=read(task,'fixed')
    for idx,mode in enumerate(modes):
        L,E=a[:,:,:,2*idx:2*idx+2].transpose(3,0,1,2)
        l,e=np.round([[obs[task,s,mode,m] for m in models] for s in seeds],12).transpose(2,0,1)
        f=frontier(l,e)
        F=frontier(L,E)
        first_l=L.argmin(2);first_e=E.argmin(2)
        stable=((first_l==l.argmin(1)[:,None])&(first_e==e.argmin(1)[:,None])).all(0)
        lost=(f[:,None,:]&~F).any((0,2))
        joined=(~f[:,None,:]&F).any((0,2))
        changes.append(dict(task=task,mode=mode,draws=1000,both_leaders_stable=n(stable),
                 stable_lost_only=n(stable&lost&~joined),stable_joined_only=n(stable&~lost&joined),
                 stable_lost_and_joined=n(stable&lost&joined),stable_front_unchanged=n(stable&~lost&~joined)))
        for x,y in combinations(range(7),2):
            if not (f[:,x]&f[:,y]).all():continue
            i,j=(x,y) if l[0,x]<l[0,y] else (y,x)
            assert (l[:,i]<l[:,j]).all() and (e[:,i]>e[:,j]).all()
            K=((L[:,:,i]<L[:,:,j])&(E[:,:,i]>E[:,:,j])).all(0)
            B=(F[:,:,i]&F[:,:,j]).all(0)
            win=(first_l==i)&(first_e==j)
            fixed.append(dict(task=task,mode=mode,loss_choice=models[i],ece_choice=models[j],
                preferences=n(K),both_on_front=n(K&B),pair_wins_both_metrics=n(K&win.all(0)),
                ece_choice_never_first_on_front=n(K&B&~(first_e==j).any(0)),
                original_leaders_stable=n(K&stable),original_leaders_stable_and_pair_on_front=n(K&stable&B),
                original_leaders_stable_but_drop=n(K&stable&~B)))
        if (task,mode)!=('higgs','raw'):continue
        R,P,G=4,5,6
        assert (L.argsort(axis=2)==np.array([4,5,3,6,0,2,1])).all()
        assert np.array_equal(F[:,:,G],first_e==G)
        kr=((L[:,:,R]<L[:,:,G])&(E[:,:,R]>E[:,:,G]))
        kp=((L[:,:,P]<L[:,:,G])&(E[:,:,P]>E[:,:,G]))
        KR,KP=kr.all(0),kp.all(0)
        assert np.array_equal(stable,KR&F[:,:,G].all(0))
        assert np.array_equal(stable,stable&KP)
        assert (n(KR),n(KP),n(stable))==(905,621,599)
        assert n(stable&~F[:,:,P].all(0))==193
        assert n(stable&F[:,:,P].all(0))==406
        assert n(KP&(F[:,:,P]&F[:,:,G]).all(0))==406
        one,gap1,dg,gseed=subset_summary('Res_GPR_pair_retained',KR,L,E,G)
        two,gap2,dp,pseed=subset_summary('both_original_leaders_retained',stable,L,E,P)
        strengths.extend([one,two])
        for k in range(3):
            kept=[z for z in range(3) if z!=k]
            u=kr[kept].all(0)
            removals.append(dict(excluded=seeds[k],eligible=n(u),dominated=n(u&dg[kept].any(0)),
                                 on_front=n(u&~dg[kept].any(0))))
        for j,s in enumerate(seeds):
            evidence.append(dict(seed=s,obs_ece_PLR_minus_GPR=e[j,P]-e[j,G],
                obs_ece_Res_minus_PLR=e[j,R]-e[j,P],gpr_first=n(first_e[j]==G),
                gpr_dominated_when_pair_kept=n(dg[j]&KR),plr_dominated_when_leaders_kept=n(dp[j]&stable)))
        # When both original winners persist, only PLR can exit and only MLP can enter.
        assert np.array_equal(stable&lost,stable&dp.any(0))
        assert np.array_equal(stable&joined,stable&F[:,:,3].any(0))
        assert n(stable&(lost|joined))==349
        assert n(stable&~(lost|joined))==250
        # Compare with the lowest ECE among candidates of strictly lower loss.
        # The sign for entry is the reverse of the sign for departure.
        exit_gpr = E[:,:,G]-np.min(E[:,:,[R,P,3]],axis=2)
        exit_plr = E[:,:,P]-E[:,:,R]
        enter_mlp = np.minimum(E[:,:,R],E[:,:,P])-E[:,:,3]
        assert np.array_equal(exit_gpr>0,dg)
        assert np.array_equal(exit_plr>0,dp)
        assert np.array_equal(enter_mlp>0,F[:,:,3])
        either = np.maximum(exit_plr,enter_mlp)
        for label,den,edge in [('GPR_exit',KR,exit_gpr),('PLR_exit',stable,exit_plr),
                               ('MLP_entry',stable,enter_mlp),('either_change',stable,either)]:
            delta=np.round(edge[:,den],12)
            freq=(delta>0).sum(0)
            size=delta.max(0)[freq>0]
            margins.append(dict(event=label,eligible=n(den),changed=len(size),
                **{f'seed_{s}':n(delta[j]>0) for j,s in enumerate(seeds)},
                **{f'exactly_{j}':n(freq==j) for j in range(4)},
                median_max_ECE=float(np.median(size)),gt_0005=n(size>0.0005),gt_001=n(size>0.001)))
        assert [r['changed'] for r in margins]==[306,193,223,349]
        assert all(sum(r[f'exactly_{i}'] for i in range(4))==r['eligible'] for r in margins)
        for k in range(1000):
            scenarios.append(dict(draw_zero_based=k,Res_GPR_pair=int(KR[k]),PLR_GPR_pair=int(KP[k]),
                both_original_leaders=int(stable[k]),PLR_on_front_all=int(F[:,k,P].all()),
                GPR_off_seeds='|'.join(str(s) for j,s in enumerate(seeds) if dg[j,k]),
                PLR_off_seeds='|'.join(str(s) for j,s in enumerate(seeds) if dp[j,k]),
                MLP_on_seeds='|'.join(str(s) for j,s in enumerate(seeds) if F[j,k,3]),
                max_GPR_gap=gap1[k],max_PLR_gap=gap2[k],
                **{f'gap_GPR_{s}':gseed[j,k] for j,s in enumerate(seeds)},
                **{f'gap_PLR_{s}':pseed[j,k] for j,s in enumerate(seeds)}))
    # Expand to seven classifiers times three probability settings.
    # Draws here resample the test rows only. All fitted maps stay fixed.
    names=[m+'/'+method for m in models for method in modes]
    L21,E21=a.reshape(3,1000,21,2).transpose(3,0,1,2)
    l21,e21=np.round([[obs[task,s,method,m] for m in models for method in modes] for s in seeds],12).transpose(2,0,1)
    f21=frontier(l21,e21)
    F21=frontier(L21,E21)
    r=names.index('TabularResNet/temperature')
    g=names.index('GPR-Net/raw')
    dom21=(L21[:,:,r]<L21[:,:,g])&(E21[:,:,r]<E21[:,:,g])
    assert not np.any(dom21&F21[:,:,g])
    for idx,s in enumerate(seeds):
        pipelines.append(dict(task=task,seed=s,observed_front='|'.join(names[k] for k in l21[idx].argsort() if f21[idx,k]),
            obs_GPRraw_minus_ResTemp_LL=l21[idx,g]-l21[idx,r],
            obs_GPRraw_minus_ResTemp_ECE=e21[idx,g]-e21[idx,r],
            ResTemp_beats_GPRraw=n(dom21[idx]),GPRraw_on_front=n(F21[idx,:,g])))
    for k in range(4):
        joint_check.append(dict(task=task,num_seeds=k,ResTemp_beats_GPRraw=n(dom21.sum(0)==k),
                                GPRraw_on_front=n(F21[:,:,g].sum(0)==k)))
    before_t=a[:,:,:,3];before_i=a[:,:,:,5]
    after_t=read(task,'refit')[:,:,:,1];after_i=read(task,'iso_scipy')[:,:,:,1]
    t,i,u,v=[z.argmin(2) for z in (before_t,before_i,after_t,after_i)]
    for z in (before_t,before_i,after_t,after_i): assert (np.diff(np.sort(z,axis=2),axis=2)[:,:,0]>0).all()
    for label,eligible in [('all',t>=0),('same_initial_winner',t==i),('different_initial_winner',t!=i)]:
        tc,ic=t!=u,i!=v
        controls.append(dict(task=task,subset=label,seed_draws=n(eligible),temperature=n(eligible&tc),
            isotonic=n(eligible&ic),temperature_only=n(eligible&tc&~ic),isotonic_only=n(eligible&ic&~tc),
            both=n(eligible&ic&tc),neither=n(eligible&~ic&~tc),
            diff_pp=100*(n(eligible&ic)-n(eligible&tc))/n(eligible)))
assert len(fixed)==4 and len(inputs)==127
for stem,rows in [('four_pairs',fixed),('dominance',strengths),('omit_seed',removals),('stable_leaders',changes),
                  ('same_winner',controls),('by_seed',evidence),('higgs_draws',scenarios),
                  ('pipelines',pipelines),('pipelines_joint',joint_check),('margins',margins)]:
    save(stem,rows)
(out/'inputs.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(base).as_posix()+'\n' for p in inputs),encoding='utf8',newline='\n')
print('PASS: 126 arrays, 4 observed frontier pairs, 1,000 shared test draws per task, direct and record-minimum frontier calculations agree.')
