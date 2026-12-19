"""Joint refitting of calibration maps, one CPU worker per trained model."""
from fixed_scores import *
from scipy.special import expit
def one(job):
    d,s,m,yc,yt,wc,wt=job
    dest=results/d/str(s)/(m+'_refit.npy')
    dest.parent.mkdir(exist_ok=True,parents=True)
    rep,src=get_model(d,s,m)
    if dest.exists():
        assert np.load(dest).shape==(1000,5)
        return
    with np.load(src,allow_pickle=False) as f:
        zc=f['z_cal'].astype(float)
        zt=f['z_test'].astype(float)
        pc=expit(zc)
        pt=f['p_raw'].astype(float)
        np.testing.assert_allclose(expit(zt),pt,rtol=1e-14,atol=1e-15)
        t=f['p_temperature']
        # Use full calibration solution only as Newton starting point.
        jj=np.flatnonzero((np.abs(t-.5)<.35)&(np.abs(zt)>.1))[0]
        start=np.log(t[jj]/(1-t[jj]))/zt[jj]
    ci=np.argsort(pc,kind='stable').astype(np.int32)
    ti=np.argsort(pt,kind='stable').astype(np.int32)
    args=[ci,ti,pc[ci],pt[ti],zc[ci],zt[ti],yc[ci],yt[ti],np.linspace(0.,1.,16)]
    assert len(yt)==500000 and len(yc)==250000
    assert all(a.flags.c_contiguous for a in args)
    def do(cal,test):
        output=np.empty((len(cal),5),dtype=np.float64)
        val=lib.refit(len(cal),len(yc),len(yt),*(a.ctypes.data for a in [cal,test,*args]),start,output.ctypes.data)
        assert val==0 and np.isfinite(output).all()
        return output
    full=do(np.ones((1,len(yc)),np.uint8),np.ones((1,len(yt)),np.uint8))[0]
    expected=[rep['modes'][mode]['metrics'][m][key] for mode in ['temperature','isotonic'] for key in ['logloss','ece15']]
    if max(abs(full[:4]-expected))>2.e-7:
        print('CHECK FULL',d,s,m,full,expected,flush=True)
    # Integer PAV is a diagnostic only. The final isotonic ECE is computed
    # independently by isotonic_replay.py using SciPy's original PAV numerics.
    assert max(abs(full[:3]-expected[:3]))<1.e-7
    arr=do(wc,wt)
    np.save(dest,arr)
    print(d,s,m,round(time.monotonic()-t0,1),'full error',max(abs(full[:4]-expected)),flush=True)
if __name__=='__main__':
    t0=time.monotonic()
    lib=compile_cpu('refit')
    lib.refit.argtypes=[c_int]*3+[c_void_p]*11+[ct.c_double,c_void_p]
    lib.refit.restype=c_int
    for d in data:
        wt,wc=weight(d,'test'),weight(d,'cal')
        yt,yc=labels(d,'test'),labels(d,'cal')
        with ThreadPoolExecutor(max_workers=int(os.getenv('CAL_WORKERS','7'))) as ex:
            list(ex.map(one,[(d,s,m,yc,yt,wc,wt) for m in models for s in seeds]))
    print('REFIT PASS')
