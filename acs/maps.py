"""One calibration partition shared across all CPU fits. No S or V outcomes."""
from common import *
from fit import good,folder,receipt,PRIOR
from scipy.special import expit
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

def make(z,y):
    def objective(t):
        return np.logaddexp(0.,(1.-2.*y)*z/np.exp(t)).mean()
    fit=minimize_scalar(objective,bounds=(-3.,3.),method="bounded",options={"xatol":1.e-8})
    assert fit.success
    best=min([0.,-3.,3.,float(fit.x)],key=objective)
    T=float(np.exp(best))
    iso=IsotonicRegression(increasing=True,out_of_bounds="clip").fit(expit(z),y)
    meta=dict(temperature=T,thresholds=len(iso.X_thresholds_),loss_raw=float(objective(0.)),
              loss_T=float(objective(best)),iso_x_hash=dig(iso.X_thresholds_),iso_y_hash=dig(iso.y_thresholds_))
    assert meta["loss_T"]<=meta["loss_raw"]
    return T,iso,meta
def run():
    setup()
    if (OUT/"choice_lock.json").exists():raise RuntimeError("Use a new run directory for new fits.")
    yc=load("cal","y").astype("f8")
    assert set(np.unique(yc))=={0.,1.}
    rows=[]
    for s in SEEDS:
        for name in MODELS+[PRIOR]:
            assert good(s,name)
            path=folder(s,name)
            with np.load(path/"logits.npz") as z:
                T,iso,info=make(z["cal"].astype("f8"),yc)
                out={"iso_x":iso.X_thresholds_,"iso_y":iso.y_thresholds_,"T":np.asarray(T)}
                for part in ("S","V"):
                    zz=z[part].astype("f8")
                    raw=expit(zz)
                    p=np.stack([raw,expit(zz/T),np.clip(iso.predict(raw),0,1)])
                    assert p.shape==(3,len(load(part,"id"))) and np.isfinite(p).all()
                    assert p.min()>=0 and p.max()<=1
                    out[part]=p
                    info[part+"_hash"]=dig(p)
                save_npz(path/"maps.npz",**out)
                rows.append(dict(seed=s,model=name,fit=sha(receipt(s,name)),**info))
            log(s,name,"maps written")
    csvout("maps.csv",rows)
    savej(PR/"maps.json",dict(utc=now(),sha256=sha(OUT/"maps.csv")))
if __name__=="__main__":run()
