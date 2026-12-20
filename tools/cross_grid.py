"""Compare the seed-wise union and the frontier of mean scores across five HIGGS grids.

Run python -B tools/cross_grid.py row_outputs.zip with NumPy and g++ (C++17).
The archive is read directly. The unrounded grids use the same 60-bin reduction
as bin_sensitivity.py. Recheck the 20-bin examples by accumulating directly into
20 bins and testing all pairwise dominance relations. Draw zero is the original.
"""

import argparse
import csv
import ctypes as ct
import hashlib
import io
import itertools
import json
import os
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

tools = Path(__file__).resolve().parent
base = tools.parent
here = base / "results/robustness"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path, nargs="?", default=base / "row_outputs.zip")
archive = parser.parse_args().archive
records = {
    n: h
    for n, _, h, _ in json.loads((base / "evidence/drive_checksums.json").read_bytes())
}


def load(f, key):
    with zipfile.ZipFile(archive) as z:
        b = z.read("original_npz/higgs/" + f)
    assert hashlib.sha256(b).hexdigest() == records["higgs/" + f]
    with np.load(io.BytesIO(b), allow_pickle=False) as arr:
        return arr[key].astype(float)


y = load("rows.npz", "y_test")
models = "XGBoost LightGBM CatBoost TabularMLP TabularResNet PLRResNet GPR-Net".split()
seeds = (42, 102, 202)
widths = (5, 10, 15, 20, 30)
B = 1000
n = len(y)
assert n == 500000 and y.sum() == 264507
meta = json.loads((base / "results/resampling.json").read_bytes())["arrays"][
    "higgs_test"
]
obs = {
    (int(r["seed"]), r["model"]): r
    for r in csv.DictReader((base / "evidence/BINARY_V1/scores.csv").open())
    if r["dataset"] == "higgs" and r["mode"] == "raw"
}


def job(spec, fn, w):
    s, m = spec
    v = load(f"{s}/{m}.npz", "p_raw")
    assert v.shape == y.shape == (n,) and np.isfinite(v).all()
    e = np.ascontiguousarray(v - y)
    b = np.searchsorted(np.linspace(0, 1, 61)[1:-1], v, side="right").astype("uint8")
    # Verify the finer partition against each direct assignment on all rows.
    for k in widths:
        direct = np.searchsorted(np.linspace(0, 1, k + 1)[1:-1], v, side="right")
        assert np.array_equal(direct, b // (60 // k))
    out = np.zeros((B + 1, 60))
    out[0] = np.bincount(b, weights=e, minlength=60)
    fn(w.ctypes.data, b.ctypes.data, e.ctypes.data, out[1:].ctypes.data, n, B)
    E = np.stack(
        [np.abs(out.reshape((B + 1, k, -1)).sum(-1)).sum(-1) / n for k in widths]
    )
    old = np.load(
        base / "results/higgs" / str(s) / (m + "_fixed.npy"), allow_pickle=False
    )
    assert abs(E[2, 0] - float(obs[s, m]["ece15"])) < 1e-12
    assert np.max(np.abs(E[2, 1:] - old[:, 1])) < 1e-12
    for j in [0, 499, 999]:
        exact = np.bincount(b, weights=w[j] * e, minlength=60)
        assert np.allclose(exact, out[j + 1], rtol=0, atol=1e-9)
    L = np.r_[float(obs[s, m]["logloss"]), old[:, 0]]
    return E, L


with tempfile.TemporaryDirectory() as tmp:
    dst = Path(tmp) / ("agg.dll" if os.name == "nt" else "agg.so")
    subprocess.run(
        [
            "g++",
            "-O3",
            "-ffp-contract=off",
            "-std=c++17",
            "-shared",
            "-static" if os.name == "nt" else "-fPIC",
            str(tools / "bin_sums.cpp"),
            "-o",
            str(dst),
        ],
        check=True,
    )
    lib = ct.CDLL(str(dst))
    fn = lib.sums
    fn.restype = None
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2
    a = Path(tmp) / "weights.npy"
    w = np.lib.format.open_memmap(a, mode="w+", dtype=np.uint8, shape=(B, n))
    rng = np.random.default_rng(meta["seed"])
    for j in range(B):
        w[j] = np.bincount(rng.integers(0, n, n), minlength=n)
    w.flush()
    with a.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
    print("Verified shared resampling weights", meta["sha256"], flush=True)
    with ThreadPoolExecutor(3) as pool:
        items = list(
            pool.map(
                job,
                itertools.product(seeds, models),
                itertools.repeat(fn),
                itertools.repeat(w),
            )
        )
    # Independent direct 20-bin sums for the rows without any seed-level change.
    with (here / "bins_draws.csv").open(encoding="utf8") as f:
        source = list(csv.DictReader(f))
    assert [int(r["draw"]) for r in source] == list(range(1, B + 1))
    pick = [
        int(r["draw"])
        for r in source
        if r["eligible_20"] == "1" and r["changes_20"] == "0"
    ]
    assert len(pick) == 91
    direct_eval = np.empty((3, 7, len(pick) + 1))
    for i, (seed, model) in enumerate(itertools.product(seeds, models)):
        p = load(f"{seed}/{model}.npz", "p_raw")
        bins = np.searchsorted(np.linspace(0, 1, 21)[1:-1], p, side="right")
        err = p - y
        direct_eval[i // 7, i % 7] = [
            np.abs(
                np.bincount(
                    bins, weights=err if j == 0 else err * w[j - 1], minlength=20
                )
            ).sum()
            / n
            for j in [0] + pick
        ]
        assert (
            np.max(abs(direct_eval[i // 7, i % 7] - items[i][0][3, [0] + pick])) < 1e-12
        )
    del w, fn
    if os.name == "nt":
        import _ctypes

        _ctypes.FreeLibrary(lib._handle)
    del lib
# Always average BEFORE rounding to 12 places. Rows at index zero are original estimates.
ece = (
    np.stack([r[0] for r in items])
    .reshape(3, 7, len(widths), B + 1)
    .transpose(2, 0, 3, 1)
)
loss = np.stack([r[1] for r in items]).reshape(3, 7, B + 1).transpose(0, 2, 1)


def evaluate(L, E):
    ll, e = np.round(L, 12), np.round(E, 12)
    assert np.all(np.diff(np.sort(e), axis=-1) > 0)
    assert np.all(np.diff(np.sort(ll), axis=-1) > 0)
    # The loss order, including its leader, is fixed here for all seeds and draws.
    order = ll.argsort()
    assert (order == order[0, 0]).all()
    ranks = order[0, 0]
    v = e[..., ranks]
    f = np.minimum.accumulate(v, axis=-1) == v
    eligible = (e.argmin(-1)[:, 1:] == e.argmin(-1)[:, 0:1]).all(0)
    diff = (f[:, 1:, :] != f[:, 0:1, :]).any(-1)
    return eligible, diff


data = []
for n, e in zip(widths, ece):
    ok, d = evaluate(loss, e)
    km, m = evaluate(loss.mean(0, keepdims=True), e.mean(0, keepdims=True))
    assert np.array_equal(ok, [bool(int(r["eligible_" + str(n)])) for r in source])
    assert np.array_equal(d.sum(0), [int(r["changes_" + str(n)]) for r in source])
    assert np.all(~ok | km)
    data.append((n, ok, d, km, m[0]))
common = np.stack([ok & km for n, ok, d, km, m in data]).all(0)
assert common.sum() == 243
rows = []
for n, ok, d, km, m in data:
    for label, keep in [("matched_per_grid", ok & km), ("matched_all_grids", common)]:
        h = d[:, keep]
        z = m[keep]
        rows.append(
            dict(
                bins=n,
                selection=label,
                eligible=keep.sum(),
                fit42=h[0].sum(),
                fit102=h[1].sum(),
                fit202=h[2].sum(),
                any_fit=h.any(0).sum(),
                mean_changed=z.sum(),
                mean_only=(z & ~h.any(0)).sum(),
                single_fit_pct=round(100 * h.mean(), 2),
                union_pct=round(100 * h.any(0).mean(), 2),
                mean_pct=round(100 * z.mean(), 2),
                independent_mean_eligible=km.sum(),
                independent_mean_changes=(km & m).sum(),
            )
        )
assert [r["mean_only"] for r in rows] == [0, 0, 0, 0, 0, 0, 7, 2, 0, 0]
assert (rows[4]["eligible"], rows[4]["any_fit"], rows[4]["mean_changed"]) == (
    599,
    349,
    76,
)


# Double-check the mean-only changes by direct pairwise dominance (no sorting).
def members(ll, e):
    a, b = np.round(ll, 12), np.round(e, 12)
    return ~(
        (a[..., None, :] < a[..., :, None]) & (b[..., None, :] < b[..., :, None])
    ).any(-1)


def label(m):
    return "|".join(models[i] for i in np.flatnonzero(m))


ll = loss[:, [0] + pick, :]
e = direct_eval.transpose(0, 2, 1)
sf = members(ll, e)
mf = members(ll.mean(0), e.mean(0))
assert (sf == sf[:, 0:1]).all()
assert (e.argmin(-1) == 6).all() and (ll.argmin(-1) == 4).all()
changed = np.where((mf != mf[0]).any(-1))[0]
# The direct check must find exactly the same draw identities and direction.
idx = widths.index(20)
_, ok, d, km, m = data[idx]
direct_ids = np.asarray(pick)[changed - 1]
assert np.array_equal(direct_ids, np.flatnonzero(ok & km & ~d.any(0) & m) + 1)
assert direct_ids.tolist() == [71, 588, 611, 716, 740, 886, 986]
assert direct_ids[common[direct_ids - 1]].tolist() == [716, 986]
assert not mf[0, 3] and mf[changed, 3].all()
assert (np.count_nonzero(mf[changed] != mf[0], axis=1) == 1).all()
dets = []
for j in [0] + changed.tolist():
    v = e[:, j, :]
    row = dict(
        draw=0 if j == 0 else pick[j - 1],
        common_to_all_5_grids="" if j == 0 else int(common[pick[j - 1] - 1]),
        mean_front=label(mf[j]),
    )
    for t, seed in enumerate(seeds):
        row["front_at_" + str(seed)] = label(sf[t, j])
        row["MLP_minus_PLR_" + str(seed)] = float(v[t, 3] - v[t, 5])
    row["MLP_minus_PLR_mean"] = float(v[:, 3].mean() - v[:, 5].mean())
    for a in (4, 5, 3, 6):
        row["mean_ECE_" + models[a]] = v[:, a].mean()
        row["mean_LL_" + models[a]] = ll[:, j, a].mean()
    dets.append(row)
for filename, records in [("cross_grid.csv", rows), ("mean_only_20.csv", dets)]:
    with (here / filename).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
print("PASS 21 raw predictors, five grids, 1,000 shared draws, 243 common draws.")
print("Direct 20-bin verification on 91 eligible draws with unchanged seed frontiers.")
print(
    "Only mean frontier changed (TabularMLP entered), one-based draws:",
    direct_ids.tolist(),
)
