"""Common paths and CPU settings. Run as python -B acs/<script>.py."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
THREADS = int(os.environ.get("ACS_THREADS","5"))
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = "1"
from pathlib import Path
from datetime import datetime, timezone
import csv,sys,hashlib,json,time,zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/acs"
PR=ROOT/"private_acs"
CODE=ROOT/"acs"
SEEDS=(42,102,202)
MODELS="XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net".split()
METHODS=("raw","temperature","isotonic")
NAMES=[m+"/"+a for a in METHODS for m in MODELS]
POOLS={"raw":list(range(7)),"add_T":list(range(7))+[11],"all":list(range(21)),
       "drop_T":[j for j in range(21) if j!=11],"temperature":list(range(7,14))}
Z=ROOT/"evidence/A100_source.zip"
URL="https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pus.zip"
ZIP=PR/"csv_pus.zip"
ROLES=("stop","cal","S","V","train")
NUM=["AGEP","SCHL","WKHP"]
CAT=["COW","MAR","OCCP","POBP","RELP","SEX","RAC1P"]
def now():return datetime.now(timezone.utc).isoformat()
def log(*args):print(now()[:19],*args,flush=True)
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def dig(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def js(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def savej(p,v):
    dest=Path(p)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+".partial")
    tmp.write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    tmp.replace(dest)
def csvout(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def save_npz(p,**a):
    dest=Path(p)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".partial")
    with tmp.open("wb") as f:np.savez_compressed(f,**a)
    tmp.replace(dest)
def load(part,var,mmap=True):
    return np.load(PR/part/(var+".npy"),mmap_mode="r" if mmap else None,allow_pickle=False)
def counts(part):
    return load(part,"counts")
def ids(part):
    return js(OUT/"split.json")["roles"][part]["ids_sha256"]
def setup():
    assert __debug__, "Enable Python assertions"
    assert sha(ROOT/"ACS_PROTOCOL.md")==js(CODE/"plan_lock.json")["sha256"]
    assert sha(Z)=="6b07ca7cff7d5d343aded8f90cebbba6f9ce8e9d32e89bfed879bd6aad502af9"
    assert THREADS>0
    PR.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    try:
        import psutil
        if sys.platform=="win32": psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except (ImportError,PermissionError):
        pass
def archived(name):
    with zipfile.ZipFile(Z) as z:
        return z.read("experiments/a100_followup/"+name+".py").decode("utf-8-sig")
