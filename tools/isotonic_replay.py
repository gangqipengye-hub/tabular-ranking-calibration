"""Replay all isotonic fits with the archived SciPy PAV implementation."""
from fixed_scores import *
from scipy.special import expit
from scipy.optimize import isotonic_regression
def one(job):
    d,s,m,yc,yt,wc,wt=job
    dest=results/d/str(s)/(m+'_iso_scipy.npy')
    if dest.exists():return
    rep,src=get_model(d,s,m)
    with np.load(src,allow_pickle=False) as f:
        pc=expit(f['z_cal'].astype(float));pt=f['p_raw'].astype(float)
    ci=np.lexsort((yc,pc)).astype(np.int32)
    ti=np.argsort(pt,kind='stable').astype(np.int32)
    pc,yc=pc[ci],yc[ci];pt,yt=pt[ti],yt[ti]
    edges=np.linspace(0.,1.,16)
    X,a,b=np.empty((3,len(yc)))
    A=[u.ctypes.data for u in (ci,pc,yc,X,a,b)]
    B=[u.ctypes.data for u in (ti,pt,yt,edges)]
    out=np.empty((nboot,3))
    for j in range(nboot):
        n=lib.group_unique(len(yc),wc[j].ctypes.data,*A)
        fit=isotonic_regression(a[:n],weights=b[:n])
        lib.eval_iso(n,len(yt),X.ctypes.data,fit.x.ctypes.data,wt[j].ctypes.data,*B,out[j].ctypes.data)
    assert np.isfinite(out).all()
    np.save(dest,out)
    print(d,s,m,round(time.monotonic()-t0,1),flush=True)
if __name__=='__main__':
    t0=time.monotonic()
    lib=compile_cpu('iso_scipy')
    lib.group_unique.argtypes=[c_int]+[c_void_p]*7
    lib.group_unique.restype=c_int
    lib.eval_iso.argtypes=[c_int]*2+[c_void_p]*8
    lib.eval_iso.restype=c_int
    for d in data:
        wt,wc=weight(d,'test'),weight(d,'cal')
        yt,yc=labels(d,'test'),labels(d,'cal')
        with ThreadPoolExecutor(max_workers=int(os.getenv('CAL_WORKERS','6'))) as ex:
            list(ex.map(one,[(d,s,m,yc,yt,wc,wt) for m in models for s in seeds]))
    print('SCIPY PAV PASS')
