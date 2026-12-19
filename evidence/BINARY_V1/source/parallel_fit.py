"""Parallel scheduler for a warm, verified run. Keep all estimators and split checks unchanged."""
from pathlib import Path
import os, sys, subprocess, json, gc
import run as r

fit=r.fit_group
LANES={'cpu':('LightGBM',),'neural':('TabularMLP','TabularResNet','PLRResNet'),
       'prior':('XGBoost',r.OOF,'GPR-Net'),'exclusive':('CatBoost',)}
assert sorted(sum(LANES.values(),()))==sorted(r.ORDER)
def worker(payload):
    root,cache,name,seed,lane,session,smoke=payload
    dev='cpu' if lane=='cpu' or smoke else 'cuda'
    errors=fit(Path(root),Path(cache),name,seed,LANES[lane],{'device':dev},session,smoke)
    if errors: raise RuntimeError(str(errors))

def schedule(root,cache,name,seed,requested,hw,run,smoke):
    if tuple(requested)!=r.ORDER: raise ValueError('Only the standard eight predictors are supported')
    if not (cache/(name+('_synthetic' if smoke else '_full')+'.npz')).is_file():
        raise RuntimeError('Warm cache required')
    rows=r.done(root/name/'rows.npz',dict(r.identity(name),smoke=smoke))
    if not rows: raise RuntimeError('No committed split')
    def ready(model):
        return bool(r.done(root/name/str(seed)/(model+'.npz'),dict(r.identity(name,seed,model),split=rows['split'])))
    missing={m for m in requested if not ready(m)}
    if not missing:
        return fit(root,cache,name,seed,requested,hw,run,smoke)
    ledger=root/('parallel_'+run+'.json')
    record=r.get_json(ledger) if ledger.exists() else dict(session=run,sha256=r.file_hash(Path(__file__)),lanes=LANES,missing_at_start={})
    record['missing_at_start'][name+'/'+str(seed)]=sorted(missing)
    r.put_json(ledger,record)
    print('[parallel]',name,seed,sorted(missing),flush=True)
    jobs={}
    def launch(lane):
        if not missing.intersection(LANES[lane]): return
        env=os.environ.copy()
        if lane=='cpu' or smoke: env['CUDA_VISIBLE_DEVICES']='-1'
        payload=json.dumps([str(root),str(cache),name,seed,lane,run,smoke])
        jobs[lane]=subprocess.Popen([sys.executable,'-B','-u',__file__,'worker',payload],env=env)
    def join(lane):
        if lane in jobs and jobs[lane].wait()!=0:
            raise RuntimeError(lane+' worker failed')
    try:
        launch('cpu')
        launch('neural')
        if missing.intersection(LANES['prior']):
            errs=fit(root,cache,name,seed,LANES['prior'],hw,run,smoke)
            if errs:raise RuntimeError(str(errs))
        join('neural')
        if 'CatBoost' in missing:
            gc.collect()
            if not smoke:
                import torch
                torch.cuda.empty_cache()
            errs=fit(root,cache,name,seed,LANES['exclusive'],hw,run,smoke)
            if errs: raise RuntimeError(str(errs))
        join('cpu')
    finally:
        for proc in jobs.values():
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
    if not all(ready(m) for m in requested): raise RuntimeError('Incomplete panel')
    return fit(root,cache,name,seed,requested,hw,run,smoke)

if __name__=='__main__':
    if sys.argv[1]=='worker': worker(json.loads(sys.argv[2]))
    else:
        r.fit_group=schedule
        raise SystemExit(r.main())
