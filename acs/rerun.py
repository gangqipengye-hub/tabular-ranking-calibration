"""Stage the source recipe in an empty work directory. Does not touch recorded tables.

Examples
--------
python -B acs/rerun.py ../income-replay --stage-only
python -B acs/rerun.py ../income-replay
python -B acs/rerun.py ../income-replay --input path/to/csv_pus.zip
"""
import argparse,sys,os,subprocess,shutil,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
SRC=Path(__file__).resolve().parents[1]
def hashfile(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def stage(target):
    if target==SRC or SRC in target.parents or target in SRC.parents:
        raise ValueError("Provide a new work folder outside the source tree.")
    recipe=sorted(p.relative_to(SRC) for p in (SRC/"acs").glob("*") if p.suffix in (".py",".cpp",".json"))
    recipe+=[Path(k) for k in ("ACS_PROTOCOL.md","evidence/A100_source.zip",
                                "results/acs/source.json","results/acs/split.json")]
    marker=target/"staging.json"
    checks={f.as_posix():hashfile(SRC/f) for f in recipe}
    if marker.exists():
        assert json.loads(marker.read_text("utf8"))==checks
        for f in recipe:assert hashfile(target/f)==checks[f.as_posix()]
    else:
        if target.exists() and any(target.iterdir()):raise FileExistsError("Use a fresh directory.")
        for f in recipe:
            (target/f).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(SRC/f,target/f)
        marker.write_text(json.dumps(checks,indent=2)+"\n",encoding="utf8")
    return target
def call(target,*args):
    cmd=[sys.executable,"-u","-B","acs/"+args[0]+".py",*args[1:]]
    print("Starting"," ".join(cmd[3:]),flush=True)
    subprocess.run(cmd,cwd=target,check=True)
def run(a):
    assert __debug__
    target=stage(a.directory.resolve())
    if a.stage_only:
        print("PASS source and pinned manifests staged. No data downloaded or models fitted.")
        return
    priv=target/"private_acs"
    res=target/"results/acs"
    if (res/"choice_lock.json").exists():
        call(target,"decide")
    else:
        if a.input and not (priv/"csv_pus.zip").exists():
            assert hashfile(a.input)==json.loads((res/"source.json").read_text("utf8"))["sha256"]
            priv.mkdir(exist_ok=True)
            pending=priv/"csv_pus.input.partial"
            shutil.copyfile(a.input,pending)
            assert hashfile(a.input)==hashfile(pending)
            pending.replace(priv/"csv_pus.zip")
        call(target,"fetch")
        # A verified --input copy bypasses the downloader's online receipt.
        marker=priv/"download.json"
        if not marker.exists():
            source=json.loads((res/"source.json").read_text("utf8"))
            assert not (priv/"prepared.json").exists()
            assert hashfile(priv/"csv_pus.zip")==source["sha256"]
            note=dict(finished=datetime.now(timezone.utc).isoformat(),source=source,
                      mode="verified local archive",event="input verified, no download")
            pending=marker.with_suffix(".partial")
            pending.write_text(json.dumps(note,indent=2)+"\n",encoding="utf8",newline="\n")
            pending.replace(marker)
        if not (priv/"prepared.json").exists():call(target,"prepare")
        if not (res/"prefix_V.json").exists():call(target,"subsets")
        call(target,"fit")
        call(target,"maps")
        call(target,"score","S")
        call(target,"decide")
    if not (priv/"scored_V.json").exists():call(target,"score","V")
    call(target,"summarize")
    call(target,"feasibility")
    call(target,"check")
    print("Local results ready. Different CPU and library versions can change fits.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--stage-only",action="store_true")
    p.add_argument("--input",type=Path)
    run(p.parse_args())
