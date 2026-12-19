"""Build transparent analysis tables from the six paired bootstrap reports."""
import csv,json,itertools,statistics,sys,math,hashlib
from pathlib import Path
from collections import Counter

DATA=('airlines','higgs')
MODES=('raw','temperature','isotonic')
SEEDS=(42,102,202)
PRI=('XGBoost','LightGBM','CatBoost','TabularMLP','TabularResNet','PLRResNet','GPR-Net')
OOF='OOF-XGBoost-Ens'

def emit(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def main(root):
    panels=[]; intervals=[]; controls=[]; robust=[]; pairs=[]; selected=[]
    for d in DATA:
        membership={m:Counter() for m in MODES}
        for s in SEEDS:
            p=root/d/str(s)
            rpt=json.loads((p/'bootstrap_1000.json').read_bytes())
            replay=json.loads((p/'rank_stability.json').read_bytes())
            raw=json.loads((p/'comparison.json').read_bytes())
            boot=rpt['bootstrap']
            assert rpt['inputs']==replay['inputs']==dict(raw['inputs'],n_boot=1000)
            assert boot['n_boot']==1000 and boot['status']=='computed' and len(boot['intervals'])==replay['replayed_intervals']==91
            assert boot['seed']==9000+s and boot['n_test']==500000 and not rpt['inputs']['smoke']
            for a in boot['intervals']:
                low,high=a['ci95']
                assert low<=high
                intervals.append(dict(data=d,seed=s,grid=a['grid'],model_a=a['a'],mode_a=a['mode_a'],model_b=a['b'],mode_b=a['mode_b'],estimate=a['estimate'],lower=low,upper=high))
            def contrast(mode,a,b,grid='15_equal'):
                entry,=[e for e in boot['intervals'] if {e['a'],e['b']}=={a,b} and e['mode_a']==e['mode_b']==mode and e['grid']==grid]
                return (entry['estimate'],*entry['ci95']) if entry['a']==a else (-entry['estimate'],-entry['ci95'][1],-entry['ci95'][0])
            for mode in MODES:
                z=rpt['modes'][mode]
                r=replay['modes'][mode]
                metrics=z['metrics']
                ranks=z['rankings']
                count=z['reversal_matrix']['logloss']
                rel=z['logloss_vs_ece15']
                assert count['auc']==count['brier']==0 and ranks['auc']==ranks['logloss']==ranks['brier']
                assert rel['comparable']==rel['pairs']==21 and all(len(g)==1 for g in ranks['ece15'])
                winner,runner=[g[0] for g in ranks['ece15'][:2]]
                assert winner==r['ece_leader']
                gap,lo,hi=contrast(mode,runner,winner)
                assert abs(gap-(metrics[runner]['ece15']-metrics[winner]['ece15']))<1e-12
                rev={tuple(sorted(v)) for v in rel['reversed_pairs']}
                membership[mode].update(rev)
                clear=0
                for a,b in itertools.combinations(PRI,2):
                    x,l,h=contrast(mode,a,b)
                    pair=tuple(sorted([a,b]))
                    flip=pair in rev
                    clear+=int(flip and l*h>0 and l*x>0)
                    pairs.append(dict(data=d,seed=s,mode=mode,a=a,b=b,reversed=int(flip),gap=x,lower=l,upper=h,
                                      resample_reversals=r['reversal_counts_by_pair'][a+' / '+b]))
                g=z['gap_sensitivity']['all'][-1]
                g2=z['gap_sensitivity']['without_gpr'][0]
                assert g['epsilon']==.001
                eq=z['reversal_matrix']['ece15_equal_mass']['ece15_equal_mass_keep_ties']
                qlo,qmed,qhi=r['reversal_quantiles']
                panels.append(dict(data=d,seed=s,mode=mode,loss_leader=ranks['logloss'][0][0],ece_leader=winner,runner=runner,
                        reversed=rel['reversals'],recurring_on_draws=r['same_ece_leader'],tied_draws=r['any_tie_draws'],
                        q025=qlo,median=qmed,q975=qhi,leader_gap=gap,lo=lo,hi=hi,interval_supported_reversals=clear,
                        equal_mass=count['ece15_equal_mass'],intact_mass=count['ece15_equal_mass_keep_ties'],mass_leader=ranks['ece15_equal_mass'][0][0],
                        ties_effect=eq,without_gpr=g2['reversals'],above001=g['reversals'],comparable001=g['comparable']))
                for a,b in [('GPR-Net',OOF),(OOF,'XGBoost'),('GPR-Net','TabularMLP'),('GPR-Net','TabularResNet')]:
                    eg,l,h=contrast(mode,a,b)
                    controls.append(dict(data=d,seed=s,mode=mode,a=a,b=b,d_auc=metrics[a]['auc']-metrics[b]['auc'],
                             d_loss=metrics[a]['logloss']-metrics[b]['logloss'],d_ece=eg,lo=l,hi=h))
                for grid,cuts in [('5_equal',[3,6,9,12]),('5_shift_first',[2,6,9,12])]:
                    v,=[b for b in z['boundaries'] if b['cut_numerators_over_15']==cuts]
                    eg,l,h=contrast(mode,'GPR-Net','TabularMLP',grid)
                    selected.append(dict(data=d,seed=s,mode=mode,grid=grid,reversed=v['reversals'],leader=v['ranking'][0][0],
                                gap_gpr_minus_mlp=eg,lower=l,upper=h))
        for m,c in membership.items():
            totals=[r['reversed'] for r in panels if r['mode']==m and r['data']==d]
            assert sum(c.values())==sum(totals)
            robust.append(dict(data=d,mode=m,all_three=sum(v==3 for v in c.values()),at_least_once=len(c),twice=sum(v==2 for v in c.values()),once=sum(v==1 for v in c.values())))
    assert len(intervals)==546 and len(panels)==18 and len(pairs)==378
    for name,rows in [('paired_intervals',intervals),('panels',panels),('pair_details',pairs),('controls',controls),('overlap',robust),('boundary',selected)]:
        emit(root/(name+'.csv'),rows)
    print('Validated 546 intervals, 378 model-pair comparisons and 18 panels.')
if __name__=='__main__':main(Path(sys.argv[1]))
