"""Resolve two historical HIGGS path typos for BINARY_V1. No changes to rows, digests or training code."""
from pathlib import Path
import hashlib
import json
import sys
import huggingface_hub as hf
import data_pipeline as dp

def prepare(cache):
    names=list(dp._SHARDS)
    actual=names.copy()
    actual[2]='data/train-00002-of-00005-084937299d5ac0ac.parquet'
    actual[3]='data/train-00003-of-00005-ad8bd8bb815e7633.parquet'
    resolution=dict(zip(names,actual))
    assert len(actual)==6 and len(set(actual))==6
    real_download=hf.hf_hub_download
    real_higgs=dp._higgs
    def download(repo_id, *, filename, repo_type, revision, cache_dir):
        if (repo_id,repo_type,revision)!=('jxie/higgs','dataset',dp._HF_REV):
            raise ValueError('Unexpected data source')
        resolved=resolution[filename]
        p=real_download(repo_id,filename=resolved,repo_type=repo_type,revision=revision,cache_dir=cache_dir)
        if dp._sha(p)!=dp._SHARDS[filename]:
            raise ValueError('HIGGS digest mismatch: '+resolved)
        print('Verified',resolved,flush=True)
        return p
    note={'revision':dp._HF_REV,'requested_to_resolved':resolution,
          'resolved_shard_sha256':dict(zip(actual,dp._SHARDS.values())),
          'note':'shard_sha256 uses the original request keys. Use resolved_shard_sha256 for actual filenames. Same file order and bytes.'}
    def with_metadata(folder,sizes,meta):
        meta.update(note)
        return real_higgs(folder,sizes,meta)
    try:
        hf.hf_hub_download=download
        dp._higgs=with_metadata
        data=dp.load_data('higgs',Path(cache))
    finally:
        hf.hf_hub_download=real_download
        dp._higgs=real_higgs
    if data['meta'].get('resolved_shard_sha256')!=note['resolved_shard_sha256']:
        raise RuntimeError('Check cache provenance')
    print('HIGGS verified',[data[p][0].shape for p in ('train','stop','cal','test')],flush=True)
    return note

if __name__=='__main__':
    note=prepare(Path(sys.argv[1]))
    dest=Path(sys.argv[2])
    note['resolver_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dest.write_text(json.dumps(note,indent=2)+'\n',encoding='utf8')
