"""Compare optimized CPU score outputs to independent full SciPy/sklearn fits."""
from prepare_weights import *
def verify():
    refs=json.loads((results/'refit_reference.json').read_bytes())
    assert len(refs)==46
    records=[]
    for v in refs:
        p=results/v['dataset']/str(v['seed'])
        files=[p/(v['model']+'_'+x+'.npy') for x in ('fixed','refit')]
        if not all(f.exists() for f in files):continue
        out=np.hstack([np.load(f,allow_pickle=False)[v['draw']] for f in files])
        iso=p/(v['model']+'_iso_scipy.npy')
        if not iso.exists():continue
        out[8:10]=np.load(iso,allow_pickle=False)[v['draw'],:2]
        err=np.abs(out-v['values'])
        if max(err[:10])>1e-8:print(v['dataset'],v['model'],v['seed'],v['draw'],err)
        records.append(err)
    if not records:print('No common files yet');return
    worst=np.max(records,axis=0)
    print('Compared',len(records),'rows. Maximum absolute differences:',worst)
    if '--partial' not in sys.argv:
        assert len(records)==46
        assert max(worst[:6])<1e-10 and max(worst[6:10])<1e-7 and worst[10]<1e-6
        info=dict(rows=len(records),max_abs_by_output=worst.tolist(),scoring_tolerance=1e-7,temperature_tolerance=1e-6)
        (results/'validation.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':verify()
