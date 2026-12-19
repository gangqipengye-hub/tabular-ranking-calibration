"""Pair choices under shared resampling, computed from saved losses and ECE.
Each draw shares test rows across fits within a task. The refitted maps also
share calibration rows, drawn independently of test rows. No training or I/O
outside this analysis directory. Run python -B tools/selection.py.
"""
import csv, itertools
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
results=root/'results'
out=results/'selection'
out.mkdir(exist_ok=True,parents=True)
models='XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net'.split()
seeds=[42,102,202]
methods=['raw','temperature','isotonic']
def csv_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
def m(v):return float(np.median(v))
def q(v,p):return float(np.quantile(v,p,method='inverted_cdf'))
def joint(z):return int(z.all(axis=0).sum())
def select(a,i):return np.take_along_axis(a,i[:,:,None],axis=2)[:,:,0]
def read_scores(d,typ):
    return np.array([[np.load(results/d/str(s)/(name+'_'+typ+'.npy'),allow_pickle=False) for name in models] for s in seeds]).transpose(0,2,1,3)
obs={(x['dataset'],int(x['seed']),x['model'],x['mode']):[float(x['logloss']),float(x['ece15'])] for x in csv_rows(root/'evidence/BINARY_V1/scores.csv')}
arch={(a['dataset'],a['variant'],frozenset((a['a'],a['b']))):a for a in csv_rows(results/'joint_pairs.csv')}
cmap={(x['dataset'],x['reference']):x for x in csv_rows(results/'joint_contrasts.csv') if x['reference']!='raw'}
pairs=[]; leaders=[]; details=[]; byseed=[]; frontiers=[]; pools=[]; shifts=[]; contrasts=[]; rivals=[]
for d in ('airlines','higgs'):
    panel=read_scores(d,'fixed')
    variants={'raw':panel[:,:,:,0:2],'temperature':panel[:,:,:,2:4],'isotonic':panel[:,:,:,4:6],
              'temperature_refit':read_scores(d,'refit')[:,:,:,:2],'isotonic_refit':read_scores(d,'iso_scipy')[:,:,:,:2]}
    for variant,arr in variants.items():
        assert arr.shape==(3,1000,7,2) and np.isfinite(arr).all()
        L,E=np.round(arr,12).transpose(3,0,1,2)
        method=variant.split('_')[0]
        raw=np.array([[obs[d,s,a,method] for a in models] for s in seeds])
        lo,eo=np.round(raw,12).transpose(2,0,1)
        front = np.array([~np.any((x[:,None]<x[None,:]) & (y[:,None]<y[None,:]), axis=0) for x,y in zip(lo,eo)])
        on_front=~np.any((L[:,:,:,None]<L[:,:,None,:]) & (E[:,:,:,None]<E[:,:,None,:]),axis=2)
        if variant==method:
            for ix,s in enumerate(seeds):
                frontiers.append(dict(dataset=d,method=method,seed=s,
                     pareto='/'.join(np.array(models)[front[ix]]),
                     logloss_min=models[lo[ix].argmin()],ece_min=models[eo[ix].argmin()],
                     logloss_ranking='/'.join(np.array(models)[lo[ix].argsort()]),ece_ranking='/'.join(np.array(models)[eo[ix].argsort()])))
        seen=0; actual=np.zeros(1000,int)
        for i,k in itertools.combinations(range(7),2):
            ld=L[:,:,k]-L[:,:,i];ed=E[:,:,k]-E[:,:,i]
            for threshold in (1.e-4,5.e-4,1.e-3):
                # Verify that the declared gap screens on the original scale agree
                # exactly with the screens after rounding for ranking.
                assert np.array_equal(abs(ed)>threshold,abs(arr[:,:,k,1]-arr[:,:,i,1])>threshold)
            assert not (ld==0).any() and not (ed==0).any()
            bL=lo[:,k]-lo[:,i]; bE=eo[:,k]-eo[:,i]
            assert not (bL==0).any() and not (bE==0).any()
            original=(bL*bE<0); flip=ld*ed<0
            actual+=flip.all(0)
            item=arch[d,variant,frozenset([models[i],models[k]])]
            assert int(item['observed_common'])==int(original.all()) and int(item['common_draws'])==joint(flip)
            if not original.all():continue
            seen+=1
            l=ld*bL[:,None]>0;e=ed*bE[:,None]>0
            assert joint(l&e)==int(item['same_direction_as_observed'])
            assert np.all(bL>0) or np.all(bL<0)
            lidx,eidx=(i,k) if bL[0]>0 else (k,i)
            key=dict(dataset=d,variant=variant,loss_pref=models[lidx],ece_pref=models[eidx])
            pairs.append(dict(**key,both_undominated_seeds=int((front[:,i]&front[:,k]).sum()),kept_on_front=joint(l&e&on_front[:,:,i]&on_front[:,:,k]),unordered=joint(flip),loss_kept=joint(l),ece_kept=joint(e),both_kept=joint(l&e),
                loss_only=joint(l)-joint(l&e),ece_only=joint(e)-joint(l&e),neither=1000-joint(l)-joint(e)+joint(l&e),
                both_min_01milli=joint(l&e&(np.abs(ed)>1e-4)),both_min_05milli=joint(l&e&(np.abs(ed)>5e-4)),both_min_1milli=joint(l&e&(np.abs(ed)>1e-3)),
                obs_ece_min_std=min(np.abs(bE)/ed.std(axis=1,ddof=1)),obs_loss_min=min(abs(bL)),obs_ece_min=min(abs(bE)),obs_ece_max=max(abs(bE))))
            if variant==method and (front[:,i]&front[:,k]).all():
                held=(l&e).all(axis=0)
                # Count draws, not individual seed-level defeats. Different rivals
                # can dominate a model in the same draw, so counts need not add up.
                for idx in (i,k):
                    dby=((L<L[:,:,idx,None]) & (E<E[:,:,idx,None])).any(axis=0)
                    for h in range(7):
                        if h in (i,k):continue
                        rivals.append(dict(**key,target=models[idx],competitor=models[h],
                            jointly_kept=int(held.sum()),dominated=int((held&dby[:,h]).sum()),
                            only_dominator=int((held&dby[:,h]&(dby.sum(1)==1)).sum())))
            if d=='higgs' and method=='temperature':
                for j,s in enumerate(seeds):
                    a=ld[j]*np.sign(bL[j]);b=ed[j]*np.sign(bE[j])
                    if method==variant:
                        shifts.append(dict(**key,seed=s,observed_egap=abs(bE[j]),
                            mean_egap=b.mean(),median_egap=m(b),sd_egap=b.std(ddof=1),
                            shift_loss_pref_ECE=E[j,:,lidx].mean()-eo[j,lidx],shift_ece_pref_ECE=E[j,:,eidx].mean()-eo[j,eidx]))
                    details.append(dict(**key,seed=s,observed_loss_gap=abs(bL[j]),observed_ece_gap=abs(bE[j]),
                         loss_q025=q(a,.025),loss_q975=q(a,.975),ece_q025=q(b,.025),ece_q975=q(b,.975),
                         loss_kept=int(l[j].sum()),ece_kept=int(e[j].sum()),both_kept=int((l[j]&e[j]).sum()),
                         observed_loss_rank=int(1+(lo[j]<lo[j,lidx]).sum()),observed_other_loss_rank=int(1+(lo[j]<lo[j,eidx]).sum()),
                         observed_ece_rank=int(1+(eo[j]<eo[j,eidx]).sum()),observed_other_ece_rank=int(1+(eo[j]<eo[j,lidx]).sum())))
        facts=next(x for x in csv_rows(results/'joint_summary.csv') if x['dataset']==d and x['variant']==variant)
        assert (seen,q(actual,.025),q(actual,.50),q(actual,.975),sum(actual==0))==tuple(int(facts[k]) for k in ('observed','q025','median','q975','zero'))
        if not variant.endswith('_refit'):continue
        fixed=variants[method].round(12)
        for z,excluded in enumerate(models):
            keep=[k for k in range(7) if k!=z]
            aa=fixed[:,:,:,1][:,:,keep].argmin(2);bb=E[:,:,keep].argmin(2)
            pools.append(dict(dataset=d,method=method,excluded=excluded,switched=int((aa!=bb).sum()),n=3000))
        old=fixed[:,:,:,1].argmin(axis=2);new=E.argmin(axis=2)
        switch=old!=new
        # Both leaders scored under the refitted maps on the same draw. This measures a
        # descriptive gap, not a deployable model-selection benefit or out-of-sample regret.
        after=select(E,old)-select(E,new)
        assert np.array_equal(after>1e-3,select(arr[:,:,:,1],old)-select(arr[:,:,:,1],new)>1e-3)
        before=select(fixed[:,:,:,1],new)-select(fixed[:,:,:,1],old)
        assert np.all((after>0)==switch) and np.all((before>0)==switch)
        assert int(switch.sum())==int(cmap[d,method]['changed_leaders'])
        ll_diff=select(L,new)-select(L,old)
        orig=eo.argmin(axis=1)[:,None]
        changed_ll=fixed[:,:,:,0].argmin(2)!=L.argmin(2)
        leaders.append(dict(dataset=d,method=method,n=3000,switch=int(switch.sum()),loss_leader_changed=int(changed_ll.sum()),
            ece_leader_retention_fixed=int((old==orig).sum()),ece_leader_retention_refit=int((new==orig).sum()),
            mcse=float(switch.mean(axis=0).std(ddof=1)/np.sqrt(1000)),switched_before_median=m(before[switch]),switched_after_median=m(after[switch]),switched_after_q90=q(after[switch],.9),
            over_01milli_after=int((after>1e-4).sum()),over_05milli_after=int((after>5e-4).sum()),over_1milli_after=int((after>1e-3).sum()),
            over_1milli_both=int(((before>1e-3)&(after>1e-3)).sum()),old_is_new_runnerup=int(((E<select(E,old)[:,:,None]).sum(axis=2)==1).sum()),
            ll_new_minus_old_median=m(ll_diff[switch]),ll_absdiff_median=m(abs(ll_diff[switch])),ll_new_worse=int((ll_diff>0).sum())))
        if method=='temperature':t_move=switch.mean(axis=0)
        else:
            diff=switch.mean(axis=0)-t_move
            contrasts.append(dict(dataset=d,isotonic_minus_temp=diff.mean(),paired_mcse=diff.std(ddof=1)/np.sqrt(1000)))
        for j,s in enumerate(seeds):
            byseed.append(dict(dataset=d,method=method,seed=s,n=1000,switch=int(switch[j].sum()),loss_leader_changed=int(changed_ll[j].sum()),switched_after_median=m(after[j][switch[j]]),over_1milli_after=int((after[j]>1e-3).sum())))
write('dominators.csv',rivals);write('differences.csv',contrasts);write('frontiers.csv',frontiers);write('leave_one_out.csv',pools);write('ece_shift.csv',shifts)
write('direction.csv',pairs);write('higgs_temperature.csv',details);write('leader_switches.csv',leaders);write('switches_by_seed.csv',byseed)
print('Original common pair-conditions (fixed maps)',sum('_refit' not in v['variant'] for v in pairs))
print('Observed reversals checked',len(arch),'entries. Four ECE leader-switch totals verified.')
for method in methods:
    print('Across training seeds',method,'both on frontier:',[(v['dataset'],v['loss_pref'],v['ece_pref'],v['both_kept'],v['kept_on_front']) for v in pairs if v['variant']==method and v['both_undominated_seeds']==3])
for refit in [False,True]:
    z=[v for v in pairs if ('_refit' in v['variant'])==refit]
    print('refit',refit,len(z),'same as unsigned',sum(v['both_kept']==v['unordered'] for v in z),'same as ECE alone',sum(v['both_kept']==v['ece_kept'] for v in z))
for v in leaders:
    z=[a['switched'] for a in pools if v['dataset']==a['dataset'] and v['method']==a['method']]
    print(v['dataset'],v['method'],v['switch'],min(z),max(z),'excl. hybrid',z[-1])

def avg_rank(values):
    y=np.asarray(values)
    return (y[:,None]>y[None,:]).sum(1)+.5*(y[:,None]==y[None,:]).sum(1)+.5
z=[v for v in pairs if '_refit' not in v['variant']]
rhos=[]
for col in ['obs_ece_min','obs_ece_min_std']:
    value=np.corrcoef(avg_rank([v[col] for v in z]),avg_rank([v['both_kept'] for v in z]))[0,1]
    rhos.append(dict(predictor=col,n=len(z),rho=value))
    print(col,'Spearman rho',value)
write('association.csv',rhos)
for gate in (True,False):
    zz=[v['both_kept'] for v in z if (v['obs_ece_min']>1.e-3)==gate]
    print('Min ECE gap above 0.001:',gate,len(zz),'min median max',min(zz),m(zz),max(zz))
