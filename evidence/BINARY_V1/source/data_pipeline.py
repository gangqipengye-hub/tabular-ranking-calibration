"""Fixed, auditable binary splits for the follow-up. No data downloads at import.

Row IDs are positions within the named, ordered source. For HIGGS the dedicated
test shard follows all five training shards. Split randomness never uses a model
seed. The smoke namespace is independent and contains only synthetic examples.
"""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
import urllib.request
import zipfile

import numpy as np
from sklearn.model_selection import train_test_split


_PARTS = ("train", "stop", "cal", "test")
_DIMS = {"airlines": 18, "higgs": 28}
_AIR_URL = "https://data.openml.org/datasets/0004/42728/dataset_42728.pq"
_AIR_COLUMNS = ("DepDelay", "Month", "DayofMonth", "DayOfWeek", "CRSDepTime",
                "CRSArrTime", "UniqueCarrier", "Origin", "Dest", "Distance")
_AIR_FEATURES = ["month", "month_sin", "month_cos", "day", "weekday",
                 "weekday_sin", "weekday_cos", "dep_HHMM", "arr_HHMM", "arr_minus_dep_HHMM",
                 "distance", "log1p_carrier", "log1p_origin", "log1p_dest", "log1p_route",
                 "carrier_ordinal", "origin_ordinal", "dest_ordinal"]
_HF_REV = "d53733cf80e5059f189f38c1b542d581377629a0"
# Hugging Face LFS sha256 fields. Auxiliary splits in this repository are excluded.
_SHARDS = {
    "data/train-00000-of-00005-72c7f0393dc7600e.parquet": "350469239e5ad979a21a38ffc132a25fdc36fce8107a9ebdfd1736f54f68ab28",
    "data/train-00001-of-00005-a8c4127747a73cd7.parquet": "82d494cfb6f478d2f5e4cbcb8a582c8c5954a9899ee3279dcbadc65cc1159cc6",
    "data/train-00002-of-00005-ad8bd8bb815e7633.parquet": "3ef30f84960bbd67b784c48dbf0040bf29cd3fdc7ab533fac514646f0df1d8eb",
    "data/train-00003-of-00005-084937299d5ac0ac.parquet": "9de71bc15d97c95a55f93d91ce45c466b732d9afbb02e0965394db177ab53c50",
    "data/train-00004-of-00005-a150f4babddbe79b.parquet": "14475d090bee5f262b644cea33d4dccc3c835c010b5ca632a8ca3fab2a5c619e",
    "data/test-00000-of-00001-f08b6fa457b24f19.parquet": "1a5e53f64df5779b14fa35daecac041cddb6f3f5ceb03dd1d9d19a7c0d00fdb9",
}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require(condition, msg):
    if not condition:
        raise ValueError(msg)


def _splits(name, y, sizes):
    n_train, n_stop, n_cal, n_test = sizes
    ids = np.arange(len(y), dtype=np.int64)
    if name == "airlines":
        train, held = train_test_split(ids, train_size=n_train, stratify=y, random_state=42)
        val, test = train_test_split(held, test_size=n_test, stratify=y[held], random_state=42)
        train.sort()
        val.sort()
        test.sort()
    else:
        train, val, test = ids[:n_train], ids[n_train:-n_test], ids[-n_test:]
    stop, cal = train_test_split(val, test_size=n_cal, stratify=y[val], random_state=42)
    stop.sort()
    cal.sort()
    return dict(zip(_PARTS, (train, stop, cal, test)))


def _air_features(df, train):
    """Phase 1.5 convention. Fit vocabulary and frequencies only on training rows."""
    import pandas as pd

    x = np.empty((len(df), 18), dtype=np.float32)
    for j, col in ((0, "Month"), (3, "DayofMonth"), (4, "DayOfWeek"),
                   (7, "CRSDepTime"), (8, "CRSArrTime"), (10, "Distance")):
        x[:, j] = df[col].to_numpy(dtype=np.float32)
    for j, period in ((0, 12.0), (4, 7.0)):
        angle = 2.0 * np.pi * x[:, j] / period
        x[:, j + 1] = np.sin(angle)
        x[:, j + 2] = np.cos(angle)
    x[:, 9] = x[:, 8] - x[:, 7]  # Historical integer convention, not elapsed minutes.

    # Compact train-only codes avoid materialising 10M Python route strings.
    # Offset -1 to 0 for indexing. An unseen code always has count zero.
    for j, col in enumerate(("UniqueCarrier", "Origin", "Dest")):
        values = df[col]
        vocab = sorted(values.iloc[train].unique().tolist())
        _require(bool(vocab), "Empty training vocabulary")
        codes = pd.Index(vocab).get_indexer(values).astype(np.int32) + 1
        counts = np.bincount(codes[train], minlength=len(vocab) + 1)
        x[:, j + 11] = np.log1p(counts[codes].astype(np.float32))
        x[:, j + 15] = codes - 1
        if col == "Origin":
            origin = codes
    route = origin.astype(np.int64) * (len(vocab) + 1) + codes
    route_counts = np.bincount(route[train], minlength=int(route.max()) + 1)
    x[:, 14] = np.log1p(route_counts[route].astype(np.float32))
    return x


def _airlines(folder, sizes, meta):
    import pandas as pd
    import pyarrow.parquet as pq

    # Read an incomplete response only in a private temporary file. Some proxies
    # return HTTP 200 with an HTML page, so check the Parquet structure as well.
    for attempt in range(3):
        path = None
        try:
            with NamedTemporaryFile(dir=folder, suffix=".pq", delete=False) as f:
                path = Path(f.name)
                with urllib.request.urlopen(_AIR_URL, timeout=180) as response:
                    _require(response.status == 200, "Expected a full OpenML response")
                    length = response.headers.get("Content-Length")
                    etag = response.headers.get("ETag")
                    for chunk in iter(lambda: response.read(4 << 20), b""):
                        f.write(chunk)
                    _require(not length or f.tell() == int(length), "Truncated OpenML file")
            parquet = pq.read_metadata(path)
            _require(parquet.num_rows == sum(sizes), "Unexpected OpenML row count")
            _require(set(_AIR_COLUMNS).issubset(parquet.schema.names), "OpenML columns changed")
            df = pd.read_parquet(path, engine="pyarrow", columns=list(_AIR_COLUMNS))
            meta.update(parquet_sha256=_sha(path), parquet_etag=etag, target="DepDelay >= 15",
                        features=_AIR_FEATURES, row_ids="zero-based original Parquet positions")
            break
        except (OSError, ValueError, EOFError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)

    _require(not df.isna().any().any(), "Unexpected missing values in Airlines source")
    y = (df["DepDelay"].to_numpy(dtype=np.float32) >= 15.0).astype(np.int8)
    indices = _splits("airlines", y, sizes)
    return _air_features(df, indices["train"]), y, indices


def _higgs(folder, sizes, meta):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    x = np.empty((sum(sizes), 28), dtype=np.float32)
    y = np.empty(len(x), dtype=np.int8)
    pos = 0
    for filename, digest in _SHARDS.items():
        if filename.startswith("data/test-"):
            _require(pos == sum(sizes[:3]), "Unexpected HIGGS training pool size")
        path = hf_hub_download("jxie/higgs", filename=filename, repo_type="dataset",
                               revision=_HF_REV, cache_dir=str(folder / "hf"))
        _require(_sha(path) == digest, f"HIGGS shard SHA-256 mismatch: {filename}")
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(65536, columns=["inputs", "label"]):
                inputs, labels = batch.column("inputs"), batch.column("label")
                _require(not inputs.null_count and not labels.null_count, "Null HIGGS data")
                _require(np.all(pc.list_value_length(inputs).to_numpy() == 28), "Bad HIGGS width")
                yi = labels.to_numpy(zero_copy_only=False)
                _require(np.all((yi == 0) | (yi == 1)), "Nonbinary HIGGS label")
                end = pos + len(yi)
                _require(end <= len(x), "Too many HIGGS rows")
                x[pos:end] = pc.list_flatten(inputs).to_numpy(zero_copy_only=False).reshape(-1, 28)
                y[pos:end] = yi
                pos = end
    _require(pos == len(x), "Truncated HIGGS split")
    meta.update(shard_sha256=_SHARDS, target="label", features="inputs[0:28]",
                row_ids="zero-based positions in ordered training shards then dedicated test")
    return x, y, _splits("higgs", y, sizes)


def _validate(data, spec):
    meta = data["meta"]
    _require(all(meta.get(k) == v for k, v in spec.items()), "Different data specification")
    if not spec["smoke"]:
        if spec["dataset"] == "higgs":
            _require(meta["shard_sha256"] == _SHARDS, "Different HIGGS source files")
        else:
            _require(len(bytes.fromhex(meta["parquet_sha256"])) == 32, "Missing Airlines SHA")
    seen = np.zeros(sum(spec["sizes"]), dtype=bool)
    for part, n in zip(_PARTS, spec["sizes"]):
        x, y, ids = data[part]
        _require(x.shape == (n, spec["width"]) and x.dtype == np.float32
                 and x.flags.c_contiguous, f"{part}: invalid features")
        for i in range(0, n, 250_000):
            _require(np.isfinite(x[i:i + 250_000]).all(), f"{part}: nonfinite features")
        _require(y.shape == (n,) and y.dtype == np.int8 and y.min() == 0 and y.max() == 1,
                 f"{part}: missing or invalid labels")
        _require(ids.shape == (n,) and ids.dtype == np.int64 and ids[0] >= 0 and ids[-1] < len(seen)
                 and (ids[1:] > ids[:-1]).all() and not seen[ids].any(), f"{part}: invalid row IDs")
        seen[ids] = True
    _require(seen.all(), "Missing source row IDs")


def _build(folder, spec):
    name, sizes = spec["dataset"], spec["sizes"]
    meta = dict(spec)
    if spec["smoke"]:
        rng = np.random.default_rng(1337 if name == "airlines" else 1338)
        x = rng.standard_normal((sum(sizes), spec["width"])).astype(np.float32)
        shift = 1.4 if name == "airlines" else 0.
        y = (x[:, 0] + x[:, 1] * x[:, 2] + rng.normal(size=len(x)) > shift).astype(np.int8)
        indices = _splits(name, y, sizes)
    else:
        builder = _airlines if name == "airlines" else _higgs
        x, y, indices = builder(folder, sizes, meta)
    data = {"meta": meta}
    for part, ids in indices.items():
        data[part] = (np.ascontiguousarray(x[ids]), y[ids], ids)
    return data


def load_data(name, cache, smoke=False):
    """Return train/stop/cal/test tuples (X, y, row IDs) and JSON-safe metadata."""
    if name not in _DIMS:
        raise ValueError(f"Unknown data source: {name}. OpenML 42728 lacks a year column.")
    folder = Path(cache)
    folder.mkdir(parents=True, exist_ok=True)
    source = _AIR_URL if name == "airlines" else "https://huggingface.co/datasets/jxie/higgs"
    version = "OpenML 42728 v1" if name == "airlines" else _HF_REV
    train = 9_000_000 if name == "airlines" else 10_000_000
    spec = {
        "dataset": name, "smoke": bool(smoke), "width": _DIMS[name],
        "sizes": [1600, 300, 300, 500] if smoke else [train, 250_000, 250_000, 500_000],
        "source": "synthetic" if smoke else source, "version": "test-v1" if smoke else version,
        "pipeline_sha256": _sha(__file__),
        "outer_split": "stratified seed 42 twice" if name == "airlines" else "ordered split",
        "validation_split": "50/50 stratified seed 42, stop and calibration disjoint",
    }
    path = folder / (name + ("_synthetic" if smoke else "_full") + ".npz")
    if path.exists():
        try:
            # Reading every ZIP member verifies its stored CRC, including metadata.
            with np.load(path, allow_pickle=False) as z:
                data = {"meta": json.loads(z["meta"].item())}
                for part in _PARTS:
                    data[part] = tuple(z[part + "_" + k] for k in ("x", "y", "ids"))
            _validate(data, spec)
            return data
        except (ValueError, TypeError, KeyError, EOFError, AttributeError, zipfile.BadZipFile) as exc:
            print(f"Rebuilding invalid data cache {path}: {exc}", flush=True)
            data = None
    data = _build(folder, spec)
    _validate(data, spec)
    payload = {part + "_" + k: value for part in _PARTS
               for k, value in zip(("x", "y", "ids"), data[part])}
    with NamedTemporaryFile(dir=folder, delete=False, suffix=".tmp") as f:
        temp = Path(f.name)
    try:
        with temp.open("wb") as f:
            np.savez(f, meta=json.dumps(data["meta"], sort_keys=True), **payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return data
