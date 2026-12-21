"""Optional CPU cross-check using repeated rows and sklearn rather than weighted PAV.

python -B tools/check_refit_examples.py row_outputs.zip
Requires the intact v1.2.0 row archive and the released score arrays.
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

from decision_costs import ROOT, SEEDS, MODELS, N, scores, choice, CAP, name

def repeated(spec, ids):
    rng = np.random.default_rng(spec["seed"])
    n = spec["rows"]
    out = {}
    for i in range(1,max(ids)+1):
        idx = rng.integers(0,n,n)
        if i in ids:
            out[i] = np.sort(idx)
    return out

def check(archive):
    # Identify every draw in which the selected combination changed.
    a = scores("higgs",20,True)
    b = scores("higgs",15,True)
    w = choice(a.mean(1).round(12), CAP)
    ids = np.flatnonzero(w!=w[0]).tolist()
    assert ids == [105,819]
    specs=json.loads((ROOT/"results/resampling.json").read_bytes())["arrays"]
    cal,test=[repeated(specs["higgs_"+s],ids) for s in ("cal","test")]
    hashes={n:h for n,_,h,_ in json.loads((ROOT/"evidence/drive_checksums.json").read_bytes())}
    def get(key):
        fname="higgs/"+key+".npz"
        with zipfile.ZipFile(archive) as z:
            buf=z.read("original_npz/"+fname)
        assert hashlib.sha256(buf).hexdigest()==hashes[fname]
        return np.load(io.BytesIO(buf),allow_pickle=False)
    with get("rows") as rows:
        yc,yt=rows["y_cal"],rows["y_test"]
    for d in ids:
        u=np.empty((len(SEEDS),3*N,3))
        y=yt[test[d]]
        for i,seed in enumerate(SEEDS):
            for j,model in enumerate(MODELS):
                with get(f"{seed}/{model}") as m:
                    raw=m["p_raw"][test[d]]
                    zc=m["z_cal"][cal[d]].astype(float)
                    zt=m["z_test"][test[d]].astype(float)
                t=np.load(ROOT/f"results/higgs/{seed}/{model}_refit.npy",allow_pickle=False)[d-1,4]
                iso=IsotonicRegression(out_of_bounds="clip").fit(expit(zc),yc[cal[d]])
                for block,p in enumerate([raw, expit(zt/t), iso.predict(raw)]):
                    q=p.clip(1.e-15,1.-1.e-15)
                    loss=-np.where(y==1,np.log(q),np.log1p(-q)).mean()
                    def ece(n):
                        bins=np.searchsorted(np.linspace(0.,1.,n+1)[1:-1],p,side="right")
                        return abs(np.bincount(bins,weights=p-y)).sum()/len(y)
                    u[i,j+N*block]=loss,ece(15),ece(20)
        ref=np.dstack([a[d,:,:,0],b[d,:,:,1],a[d,:,:,1]])
        err=np.abs(u-ref).max(axis=(0,1))
        assert err.max() < 1.e-10,err
        avg=u.mean(0)
        ordered=avg[:,0].argsort()
        pick=next(j for j in ordered if avg[j,2]<=CAP)
        assert pick==w[d]
        print("draw",d,name(pick),"max |error| (loss, ECE15, ECE20)",err,flush=True)
    print("PASS both exceptions. 126 classifier/seed/output cases on repeated test rows.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    check(parser.parse_args().archive)
