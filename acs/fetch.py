"""Stream the original government release to local storage. No extraction to disk."""
from common import *
import requests

def obtain():
    setup()
    tmp=ZIP.with_suffix(".download")
    if ZIP.exists():
        assert sha(ZIP)==js(OUT/"source.json")["sha256"]
        log("verified existing input")
        return
    for attempt in range(1,9):
        try:
            log("request",attempt)
            with requests.get(URL,stream=True,timeout=(22,100)) as r:
                r.raise_for_status()
                total=int(r.headers.get("Content-Length","0"))
                received=0
                with tmp.open("wb") as f:
                    for block in r.iter_content(1<<20):
                        f.write(block)
                        received+=len(block)
                        if received%(32<<20)==0:log(received, "/", total)
                assert total==0 or received==total
                with zipfile.ZipFile(tmp) as z:
                    assert z.testzip() is None
                    members=[k for k in sorted(z.namelist()) if "psam_p" in k.lower() and k.lower().endswith(".csv")]
                    assert members
                info=dict(archive=ZIP.name,url=URL,bytes=received,sha256=sha(tmp),person_files=members)
                ref=OUT/"source.json"
                if ref.exists():assert js(ref)==info, "The Census file has changed. Check the release."
                savej(ref,info)
                tmp.replace(ZIP)
                savej(PR/"download.json",dict(finished=now(),source=info))
                log("verified",info)
                return
        except (requests.exceptions.RequestException,zipfile.BadZipFile) as exc:
            log(type(exc).__name__,str(exc)[:190])
            if attempt==8:raise
            time.sleep(min(attempt*2,10))
if __name__=="__main__":obtain()
